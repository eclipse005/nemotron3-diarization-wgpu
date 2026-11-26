//! GPU backend: device layer, compute kernels and the engine that drives them.
//!
//! Layout:
//!
//! * [`device`] — wgpu device/queue wrapper: adapter selection, capability
//!   probing, the on-disk pipeline cache, host→device staging ([`Uploader`]) and the
//!   blocking device→host readback.
//! * [`kernels`] — pipeline collection ([`Pipes`]) and the dispatch layer
//!   ([`Kernels`]): bind groups, the uniform ring, the selected GEMM tiles and one
//!   method per kernel.
//! * [`gemm_wgsl`] — the two GEMM WGSL template families: the fused `vec4` linear
//!   one (`C = epilogue(A @ W_T + bias)`, three tile tiers x four epilogues) and the
//!   strided attention pair, plus the tile-selection policies.
//! * [`row_ops_wgsl`] — the generated `ln` / `attn_sm` kernels, specialised on the
//!   adapter's subgroup width.
//! * [`shaders/*.wgsl`] — the fixed shaders, included with `include_str!`.
//! * [`bench`] — kernel-level benchmark and validation probes (`gpu_check`).
//!
//! [`GpuEngine`] is the production surface: it owns the tower/head weights as
//! GPU buffers plus their bind groups, and offers the whole-window forward the
//! chunk loop calls. The speaker cache stays on the CPU: it is a ranking over a
//! few hundred frames, not a GEMM.
//!
//! # One submit per window
//!
//! The encoder and the head touch **disjoint** uniforms and disjoint scratch, so a
//! window is recorded into a single `CommandEncoder`: upload → 31 tower blocks →
//! head → `copy_buffer_to_buffer` into a persistent `MAP_READ` staging buffer, then
//! one `submit` and one `poll`. The earlier shape did three submits per window plus a
//! fresh staging allocation per readback, and that overhead dominated the streaming
//! modes at their small sequence lengths.

pub mod bench;
mod device;
mod flash_attn_wgsl;
mod gemm_wgsl;
mod kernels;
mod row_ops_wgsl;

pub use device::{
    api_rank, classify_subgroup_mode, device_class_rank, effective_max_binding_for, DeviceSelector,
    Gpu, SubgroupMode, Uploader,
};
pub use gemm_wgsl::{
    gemm_shared_bytes, linear_gemm_wgsl, linear_prefers_narrow, pick_linear_tile,
    select_linear_tiles, select_linear_tiles_for, select_strided_gemm_config, GemmEpilogue,
    GemmTile, LinearGemmConfig, GEMM_128X64_K32_BYTES, GEMM_128X64_K32_F16_BYTES,
    GEMM_64X64_K16_BYTES, GEMM_64X64_K16_F16_BYTES, GEMM_64X64_K32_BYTES, GEMM_64X64_K32_F16_BYTES,
};
pub use flash_attn_wgsl::{
    flash_attn_grid, flash_attn_wgsl, select_flash_attn, FlashAttnCfg, FlashAttnOverride,
    FlashAttnPlan, FLASH_32X16_BYTES, FLASH_64X16_BYTES, FLASH_64X32_BYTES, FLASH_HEAD_DIM,
};
pub use kernels::{AttnShape, FallbackAttnPipes, GemmTiles, Kernels, StridedGemm};
pub use row_ops_wgsl::{attn_sm_rows_per_wg, attn_sm_wgsl, ln_wgsl, LN_FAST_COLS};

use crate::config::{AudioConfig, HeadConfig, ModelConfig};
use crate::error::{DiarizationError, Result};
use crate::model::Chunk;
use crate::weights::Weights;

pub(crate) const MAX_SEQ: usize = 1024;
pub(crate) const P: &str = "model.audio_tower";

/// Op classes [`GpuEngine::bench_stages`] can switch on and off individually.
pub const S_LN: u32 = 1 << 0;
pub const S_QKV: u32 = 1 << 1;
pub const S_ROPE: u32 = 1 << 2;
pub const S_QK: u32 = 1 << 3;
pub const S_SM: u32 = 1 << 9;
pub const S_PV: u32 = 1 << 10;
pub const S_ATTN: u32 = S_QK | S_SM | S_PV;
pub const S_O: u32 = 1 << 4;
pub const S_ADD: u32 = 1 << 5;
pub const S_FC1: u32 = 1 << 6;
pub const S_GELU: u32 = 1 << 7;
pub const S_FC2: u32 = 1 << 8;
pub const S_ALL: u32 = S_LN | S_QKV | S_ROPE | S_ATTN | S_O | S_ADD | S_FC1 | S_GELU | S_FC2;

/// The sorted adapter list, for `--list-devices`. Indexes match [`DeviceSelector`]'s
/// `#N` / `backend:N` forms.
pub fn list_devices() -> Result<Vec<wgpu::AdapterInfo>> {
    device::Gpu::list_devices()
}

fn rope_tables(seq: usize, hd: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0f64 / theta.powf(2.0 * i as f64 / hd as f64)) as f32)
        .collect();
    let mut cos = vec![0.0f32; seq * hd];
    let mut sin = vec![0.0f32; seq * hd];
    for p in 0..seq {
        let pos = p as f32;
        for i in 0..half {
            let a = pos * inv[i];
            cos[p * hd + i] = a.cos();
            sin[p * hd + i] = a.sin();
            cos[p * hd + half + i] = cos[p * hd + i];
            sin[p * hd + half + i] = sin[p * hd + i];
        }
    }
    (cos, sin)
}

pub(crate) struct Ln {
    pub(crate) w: wgpu::Buffer,
    pub(crate) b: wgpu::Buffer,
}

pub(crate) struct Linear {
    pub(crate) w: wgpu::Buffer,
    /// Bias, or the shared dummy bias for the layers that have none (the packed QKV
    /// projection and the embedder). `has_bias` in the GEMM uniform is what selects
    /// it, so binding a dummy is not a numerical difference — it keeps every bind
    /// group shape-identical without an `Option` at every use site.
    pub(crate) b: wgpu::Buffer,
    pub(crate) out: usize,
    pub(crate) inn: usize,
}

pub(crate) struct GpuBlock {
    pub(crate) ln1: Ln,
    /// Q, K and V stacked row-wise into one `[3h, h]` weight. They are mutually
    /// independent given the same A, so they run as one `n = 3h` GEMM: that is 12
    /// workgroups instead of three dispatches of 4, which is what actually fills
    /// six SMs (and all of them at `gy = 1`, i.e. every ultra-low-latency window).
    pub(crate) qkv: Linear,
    pub(crate) o: Linear,
    pub(crate) ln2: Ln,
    pub(crate) fc1: Linear,
    pub(crate) fc2: Linear,
}

/// Scratch sized for `MAX_SEQ` encoder frames.
pub(crate) struct Scratch {
    pub(crate) x: wgpu::Buffer,
    pub(crate) res: wgpu::Buffer,
    pub(crate) n: wgpu::Buffer,
    /// `[MAX_SEQ, 3*h]` holding Q, K and V as three contiguous column blocks.
    pub(crate) qkv: wgpu::Buffer,
    pub(crate) ctx: wgpu::Buffer,
    pub(crate) ff: wgpu::Buffer,
    pub(crate) proj: wgpu::Buffer,
    pub(crate) up: wgpu::Buffer,
    pub(crate) logits: wgpu::Buffer,
    pub(crate) cos: wgpu::Buffer,
    pub(crate) sin: wgpu::Buffer,
    pub(crate) stacked: wgpu::Buffer,
    /// `[frames, hh*3]` staging for the sub-pixel conv's im2col.
    pub(crate) conv_col: wgpu::Buffer,
    /// `[heads, seq, seq]` attention scores, reused in place as the probabilities.
    ///
    /// **`None` under FlashAttention-2**, which keeps the scores in registers and
    /// never allocates the 32 MiB. Created on demand by
    /// [`GpuEngine::ensure_fallback_attn`] when the 3-dispatch path is requested.
    pub(crate) scores: Option<wgpu::Buffer>,
}

pub(crate) struct Unis {
    pub(crate) embed: wgpu::Buffer,
    pub(crate) qkv: wgpu::Buffer,
    pub(crate) chk: wgpu::Buffer,
    pub(crate) o: wgpu::Buffer,
    pub(crate) fc1: wgpu::Buffer,
    pub(crate) fc2: wgpu::Buffer,
    pub(crate) ln: wgpu::Buffer,
    /// `seq, heads, hd, hidden, row_stride` for the single-dispatch Q+K RoPE.
    pub(crate) rope_qk: wgpu::Buffer,
    pub(crate) attn_qk: wgpu::Buffer,
    pub(crate) attn_sm: wgpu::Buffer,
    pub(crate) attn_pv: wgpu::Buffer,
    /// `seq, valid, heads, hidden, scale, _p0.._p2` for the single-dispatch
    /// FlashAttention-2 kernel.
    pub(crate) flash: wgpu::Buffer,
    pub(crate) proj: wgpu::Buffer,
    pub(crate) conv: wgpu::Buffer,
    pub(crate) conv_gemm: wgpu::Buffer,
    pub(crate) dense: wgpu::Buffer,
    pub(crate) outp: wgpu::Buffer,
}

/// One layer's prebuilt bind groups.
///
/// All four linear GEMM bind groups are built against the family's single explicit
/// `BindGroupLayout`, so the *same* bind group drives `128x64`, `64x64` and
/// `64x64k16` and any of the four epilogues — `Kernels::linear` only changes the
/// pipeline, never the bind group. The residual epilogues read and write
/// `scratch.x` in place, which is why `o` and `fc2` bind `scratch.x` as their output
/// instead of a separate accumulator buffer.
pub(crate) struct LayerBg {
    pub(crate) ln1: wgpu::BindGroup,
    pub(crate) qkv: wgpu::BindGroup,
    pub(crate) o: wgpu::BindGroup,
    pub(crate) ln2: wgpu::BindGroup,
    pub(crate) fc1: wgpu::BindGroup,
    pub(crate) fc2: wgpu::BindGroup,
}

/// The three bind groups of the 3-dispatch attention path. They alias `scores`, so
/// they exist only when that buffer does.
pub(crate) struct FallbackAttnBg {
    pub(crate) qk: wgpu::BindGroup,
    pub(crate) sm: wgpu::BindGroup,
    pub(crate) pv: wgpu::BindGroup,
}

pub(crate) struct SharedBg {
    pub(crate) input_ln: wgpu::BindGroup,
    pub(crate) final_ln: wgpu::BindGroup,
    pub(crate) embed: wgpu::BindGroup,
    pub(crate) rope_qk: wgpu::BindGroup,
    /// The 3-dispatch attention bind groups: `None` when FlashAttention-2 runs.
    pub(crate) fallback: Option<FallbackAttnBg>,
    /// `qkv -> ctx` for the fused kernel: `None` when the 3-dispatch path runs.
    pub(crate) flash: Option<wgpu::BindGroup>,
    pub(crate) proj: wgpu::BindGroup,
    pub(crate) conv: wgpu::BindGroup,
    pub(crate) conv_gemm: wgpu::BindGroup,
    pub(crate) dense: wgpu::BindGroup,
    pub(crate) outp: wgpu::BindGroup,
}

/// QK^T and PV for one attention step, as two strided GEMMs with the head index in
/// `workgroup_id.z`.
///
/// `q`/`k`/`v` are `[seq, heads*hd]` row-major, so both operands carry a row stride
/// of `hidden` and the head offset is `z * head_dim`. The scores buffer is
/// `[heads, seq, seq]`, which is also the layout PV wants for its A operand.
/// `qkv_base` is the element offset of the K (resp. V) block inside the packed
/// `[seq, 3*hidden]` buffer; both the encoder and the self-checks feed the strided
/// kernels the same packed buffer, so the offset is part of the contract and is
/// covered by `ATTN_GEMM_CHECK` rather than assumed.
///
/// The grids come from [`GemmTiles`], never from the `GEMM_BM`/`GEMM_BN` constants:
/// on a 16 KiB adapter QK is a 64x64 instantiation and a 128-row grid would compute
/// only the first half of every tile.
pub(crate) fn attn_gemms(
    seq: u32,
    heads: u32,
    hd: u32,
    hidden: u32,
    tiles: GemmTiles,
) -> (StridedGemm, StridedGemm) {
    let (qk_grid, pv_grid) = tiles.attn(seq, heads, hd);
    // Q, K and V are three *column blocks* of one `[seq, 3*hidden]` buffer, so the
    // row stride of every operand is `3*hidden` -- not `hidden` -- and the block
    // identity is a column offset, not a flat `seq*hidden` offset. Using the old
    // per-matrix numbers makes QK read K from the wrong row of every row but the
    // first, and the scores come out with the wrong sign and magnitude.
    let rs = 3 * hidden;
    let kbase = hidden;
    let vbase = 2 * hidden;
    let qk = StridedGemm {
        m: seq,
        n: seq,
        k: hd,
        a_rs: rs,
        a_base: 0,
        a_cs: 1,
        a_zs: hd,
        w_rs: rs,
        w_base: kbase,
        w_cs: 1,
        w_zs: hd,
        c_rs: seq,
        c_base: 0,
        c_zs: seq * seq,
        gx: qk_grid.0,
        gy: qk_grid.1,
        gz: qk_grid.2,
    };
    let pv = StridedGemm {
        m: seq,
        n: hd,
        k: seq,
        a_rs: seq,
        a_base: 0,
        a_cs: 1,
        a_zs: seq * seq,
        w_rs: 1,
        w_base: vbase,
        w_cs: rs,
        w_zs: hd,
        c_rs: hidden,
        c_base: 0,
        c_zs: hd,
        gx: pv_grid.0,
        gy: pv_grid.1,
        gz: pv_grid.2,
    };
    (qk, pv)
}

pub struct GpuEngine {
    pub(crate) k: Kernels,
    pub(crate) cfg: AudioConfig,
    pub(crate) head_cfg: HeadConfig,
    pub(crate) sub: usize,
    pub(crate) embed: Linear,
    pub(crate) layers: Vec<GpuBlock>,
    pub(crate) scratch: Scratch,
    pub(crate) unis: Unis,
    pub(crate) layer_bg: Vec<LayerBg>,
    pub(crate) shared_bg: SharedBg,
    /// Persistent host-to-device staging for the per-window encoder input.
    pub(crate) uploader: Uploader,
    /// Persistent `[MAX_SEQ * up, num_speakers]` logit staging, read back once per
    /// window with no allocation and no extra submit.
    pub(crate) readback_logits: wgpu::Buffer,
    /// Persistent `[MAX_SEQ, hidden]` staging for the encoder output.
    pub(crate) readback_embed: wgpu::Buffer,
    pub(crate) cos_data: Vec<f32>,
    pub(crate) sin_data: Vec<f32>,
}

impl GpuEngine {
    /// Best GPU (fail if there is none). Prefer [`Self::load_with_device`] in code
    /// that can choose.
    pub fn load(model: &ModelConfig, w: &Weights) -> Result<Self> {
        Self::load_with_device(model, w, &DeviceSelector::Gpu)
    }

    /// Open the model on the adapter `selector` names.
    ///
    /// Weight buffers are filled straight from the memory-mapped checkpoint
    /// ([`Weights::tensor_bytes`]), so no 417-tensor `Vec<f32>` copy is made, and the
    /// three Q/K/V projections are written into **one** `[3*out, inn]` buffer at byte
    /// offsets with no host concatenation. Every buffer is validated against
    /// [`Gpu::effective_max_binding`] before it is created, so an adapter with a small
    /// binding limit fails with a named buffer instead of a validation error deep in
    /// a dispatch.
    pub fn load_with_device(
        model: &ModelConfig,
        w: &Weights,
        selector: &DeviceSelector,
    ) -> Result<Self> {
        let load_prof = std::env::var("LOAD_PROFILE").is_ok();
        let t_load = std::time::Instant::now();
        let cfg = model.audio_config.clone();
        let head_cfg = model.head_config.clone();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hh = head_cfg.hidden_size;
        let up = cfg.subsampling_factor;
        let ns = head_cfg.num_speakers;
        let kv = cfg.num_key_value_heads;
        let hd = h / cfg.num_attention_heads;
        let nh = cfg.num_attention_heads;
        let mels = cfg.num_mel_bins;
        // The attention path is decided here, once, from the adapter's capabilities
        // and the geometry — *not* from `has_f16()` or any other proxy.
        let mut k = Kernels::new_with_device_attn(
            selector,
            AttnShape::for_model(nh as u32, hd as u32),
        )?;
        let t_device = t_load.elapsed();

        let limit = k.gpu().effective_max_binding();
        let check = |label: &str, bytes: u64| -> Result<()> {
            if bytes > limit {
                Err(DiarizationError::Gpu(format!(
                    "buffer `{label}` needs {bytes} bytes, over the adapter's effective max \
                     binding of {limit} bytes"
                )))
            } else {
                Ok(())
            }
        };

        // Everything that goes to the device is *planned* here and uploaded in one
        // batched pass after the last tensor is known: a `write_buffer` per tensor
        // costs ~0.5 s for this checkpoint, one staging pass ~0.15 s. The slices point
        // straight into the memory map, so nothing is copied on the host side.
        let uploads: std::cell::RefCell<Vec<(wgpu::Buffer, u64, &[u8])>> =
            std::cell::RefCell::new(Vec::new());
        // `(temporary [N, K] buffer, [K, N_pad] destination, N, K)`. The temporaries
        // are dropped as soon as the one transpose submission is queued, so steady
        // state VRAM is unchanged by the pre-transpose.
        type Transpose = (wgpu::Buffer, wgpu::Buffer, u32, u32);
        let transposes: std::cell::RefCell<Vec<Transpose>> = std::cell::RefCell::new(Vec::new());
        let plan = |label: &str, name: &str, shape: &[usize]| -> Result<wgpu::Buffer> {
            let bytes = w.tensor_bytes(name, shape)?;
            check(name, bytes.len() as u64)?;
            let buf = k.gpu().storage(label, bytes.len() as u64);
            uploads.borrow_mut().push((buf.clone(), 0, bytes));
            Ok(buf)
        };
        // A linear weight, uploaded as row-major `[N, K]` and pre-transposed **on the
        // GPU** into `[K, N_pad]` with `N_pad = (N + 3) & !3`. The GEMM reads that
        // layout with aligned `vec4`s on both operands; see `gemm_wgsl`.
        let plan_linear =
            |label: &str, name: &str, shape: &[usize], n: usize, kk: usize| -> Result<wgpu::Buffer> {
            let bytes = w.tensor_bytes(name, shape)?;
            check(name, bytes.len() as u64)?;
            let npad = (n + 3) & !3;
            let dst_label = format!("{label}.T");
            let dst_bytes = (kk * npad * 4) as u64;
            check(&dst_label, dst_bytes)?;
            let src = k.gpu().storage(&format!("{label}.src"), bytes.len() as u64);
            uploads.borrow_mut().push((src.clone(), 0, bytes));
            let dst = k.gpu().storage(&dst_label, dst_bytes);
            transposes.borrow_mut().push((src, dst.clone(), n as u32, kk as u32));
            Ok(dst)
        };
        let lin = |name: &str, out: usize, inn: usize, bias: Option<&str>| -> Result<Linear> {
            let wbuf = plan_linear(name, name, &[out, inn], out, inn)?;
            let b = match bias {
                Some(bn) => plan(bn, bn, &[out])?,
                None => k.dummy_bias().clone(),
            };
            Ok(Linear { w: wbuf, b, out, inn })
        };
        // Q, K and V are independent, so stack the three `[out, inn]` weights into one
        // `[3*out, inn]` buffer and let a single GEMM produce all three. `out` is the
        // same for all three because this model is MHA, not GQA
        // (`num_key_value_heads == num_attention_heads`); the shape check inside
        // `tensor_bytes` is what keeps that assumption honest.
        let lin3 = |pfx: &str, out: usize, inn: usize| -> Result<Linear> {
            let part = out * inn * 4;
            let label = format!("{pfx}.self_attn.qkv");
            let n = 3 * out;
            let npad = (n + 3) & !3;
            check(&label, (inn * npad * 4) as u64)?;
            let src = k.gpu().storage(&format!("{label}.src"), (3 * part) as u64);
            for (i, which) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                let name = format!("{pfx}.self_attn.{which}.weight");
                let bytes = w.tensor_bytes(&name, &[out, inn])?;
                // Three copies into one buffer at byte offsets: the host never builds
                // the `[3*out, inn]` concatenation.
                uploads.borrow_mut().push((src.clone(), (i * part) as u64, bytes));
            }
            let dst = k.gpu().storage(&format!("{label}.T"), (inn * npad * 4) as u64);
            transposes.borrow_mut().push((src, dst.clone(), n as u32, inn as u32));
            Ok(Linear { w: dst, b: k.dummy_bias().clone(), out: n, inn })
        };
        let ln = |prefix: &str| -> Result<Ln> {
            let wn = format!("{prefix}.weight");
            let bn = format!("{prefix}.bias");
            Ok(Ln { w: plan(&wn, &wn, &[h])?, b: plan(&bn, &bn, &[h])? })
        };

        let embed = lin(
            &format!("{P}.embedder.projection.weight"),
            h,
            cfg.subsampling_factor * cfg.num_mel_bins,
            None,
        )?;
        let input_ln = ln(&format!("{P}.input_layer_norm"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let b = format!("{P}.layers.{i}");
            layers.push(GpuBlock {
                ln1: ln(&format!("{b}.layer_norm1"))?,
                qkv: lin3(&b, kv * hd, h)?,
                o: lin(
                    &format!("{b}.self_attn.o_proj.weight"),
                    h,
                    h,
                    Some(&format!("{b}.self_attn.o_proj.bias")),
                )?,
                ln2: ln(&format!("{b}.layer_norm2"))?,
                fc1: lin(
                    &format!("{b}.mlp.fc1.weight"),
                    inter,
                    h,
                    Some(&format!("{b}.mlp.fc1.bias")),
                )?,
                fc2: lin(
                    &format!("{b}.mlp.fc2.weight"),
                    h,
                    inter,
                    Some(&format!("{b}.mlp.fc2.bias")),
                )?,
            });
        }
        let final_ln = ln(&format!("{P}.layer_norm"))?;
        let proj = lin("model.proj.weight", hh, h, Some("model.proj.bias"))?;
        // `conv.weight` is `[hh*up, hh, 3]`, i.e. already the `[N, K]` matrix the
        // im2col layout produces; only the declared shape differs.
        let conv_w = plan_linear(
            "model.upsampler.conv.weight",
            "model.upsampler.conv.weight",
            &[hh * up, hh, 3],
            hh * up,
            hh * 3,
        )?;
        let conv_b = plan(
            "model.upsampler.conv.bias",
            "model.upsampler.conv.bias",
            &[hh * up],
        )?;
        let dense = lin("classifier.dense.weight", hh, hh, Some("classifier.dense.bias"))?;
        let out = lin(
            "classifier.out_proj.weight",
            ns,
            hh,
            Some("classifier.out_proj.bias"),
        )?;

        k.gpu().upload_many(&uploads.borrow());
        // One compute pass for every weight transpose, then drop the row-major
        // temporaries: the `[K, N_pad]` buffers are all the model keeps. All the `N`
        // values here (512, 1536, 2048, 192, 8) are multiples of 4, so `N_pad == N`
        // and the padded buffers are exactly the size of the originals.
        {
            let tre = std::mem::take(&mut *transposes.borrow_mut());
            k.begin();
            {
                let mut enc = k.encoder();
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (src, dst, n, kk) in &tre {
                        k.transpose_2d(&mut pass, src, dst, *n, *kk);
                    }
                }
                k.submit(enc);
            }
            drop(tre);
        }
        let t_weights = t_load.elapsed();
        // `scores` is the 3-dispatch path's `[heads, MAX_SEQ, MAX_SEQ]` matrix. Under
        // FlashAttention-2 it is never allocated — that 32 MiB is one of the things
        // the fused kernel removes — so it is only validated and created when the
        // fallback path is the one that runs. When `NEMOTRON_FLASH_ATTN=off` forces
        // the fallback on an adapter whose binding limit cannot hold it, the check
        // below is what turns that into a named error instead of a validation
        // failure deep inside a dispatch.
        let mut scratch_dims: Vec<(&str, usize)> = vec![
            ("x", MAX_SEQ * h),
            ("res", MAX_SEQ * h),
            ("n", MAX_SEQ * h),
            ("qkv", MAX_SEQ * 3 * h),
            ("ctx", MAX_SEQ * h),
            ("ff", MAX_SEQ * inter),
            ("proj", MAX_SEQ * up * hh),
            ("up", MAX_SEQ * up * hh),
            ("logits", MAX_SEQ * up * ns),
            ("cos", MAX_SEQ * hd),
            ("sin", MAX_SEQ * hd),
            ("stacked", MAX_SEQ * up * mels),
            ("conv_col", MAX_SEQ * hh * 3),
        ];
        let use_flash = k.uses_flash_attn();
        if !use_flash {
            scratch_dims.push(("scores", nh * MAX_SEQ * MAX_SEQ));
        }
        for (label, n) in scratch_dims {
            check(label, (n * 4) as u64)?;
        }
        let scratch = Scratch {
            x: k.storage("x", MAX_SEQ * h),
            res: k.storage("res", MAX_SEQ * h),
            n: k.storage("n", MAX_SEQ * h),
            qkv: k.storage("qkv", MAX_SEQ * 3 * h),
            ctx: k.storage("ctx", MAX_SEQ * h),
            ff: k.storage("ff", MAX_SEQ * inter),
            proj: k.storage("proj", MAX_SEQ * up * hh),
            up: k.storage("up", MAX_SEQ * up * hh),
            logits: k.storage("logits", MAX_SEQ * up * ns),
            cos: k.storage("cos", MAX_SEQ * hd),
            sin: k.storage("sin", MAX_SEQ * hd),
            stacked: k.storage("stacked", MAX_SEQ * up * mels),
            scores: if use_flash {
                None
            } else {
                Some(k.storage("scores", nh * MAX_SEQ * MAX_SEQ))
            },
            conv_col: k.storage("conv_col", MAX_SEQ * hh * 3),
        };

        let readback_bytes = ((MAX_SEQ * up * ns * 4) as u64, (MAX_SEQ * h * 4) as u64);
        check("readback_logits", readback_bytes.0)?;
        check("readback_embed", readback_bytes.1)?;
        let readback_logits = k.gpu().device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_logits"),
            size: readback_bytes.0,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_embed = k.gpu().device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_embed"),
            size: readback_bytes.1,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (rope_cos, rope_sin) = rope_tables(MAX_SEQ, hd, cfg.rope_parameters.rope_theta);
        k.gpu().upload_f32(&scratch.cos, &rope_cos);
        k.gpu().upload_f32(&scratch.sin, &rope_sin);

        let unis = Unis {
            embed: k.make_uniform("u_embed"),
            qkv: k.make_uniform("u_qkv"),
            chk: k.make_uniform("u_chk"),
            o: k.make_uniform("u_o"),
            fc1: k.make_uniform("u_fc1"),
            fc2: k.make_uniform("u_fc2"),
            ln: k.make_uniform("u_ln"),
            rope_qk: k.make_uniform32("u_rope_qk"),
            attn_qk: k.make_uniform64("u_attn_qk"),
            attn_sm: k.make_uniform("u_attn_sm"),
            attn_pv: k.make_uniform64("u_attn_pv"),
            flash: k.make_uniform32("u_flash"),
            proj: k.make_uniform("u_proj"),
            conv: k.make_uniform("u_conv"),
            conv_gemm: k.make_uniform("u_conv_gemm"),
            dense: k.make_uniform("u_dense"),
            outp: k.make_uniform("u_out"),
        };
        let dummy = k.dummy_bias().clone();
        let ln_p = k.pipes().ln.clone();
        let rope_p = k.pipes().rope_qk.clone();
        let col3_p = k.pipes().col3.clone();
        let layer_bg: Vec<LayerBg> = layers
            .iter()
            .map(|b| LayerBg {
                ln1: k.bind5(&ln_p, &scratch.x, &b.ln1.w, &b.ln1.b, &scratch.n, &unis.ln),
                qkv: k.bind_linear(&scratch.n, &b.qkv.w, &dummy, &scratch.qkv, &unis.qkv),
                // `o` adds its result onto the residual in `scratch.x` in place, which
                // is what removes the separate `add` dispatch. Its input is `ctx`, so
                // the read and the write never alias.
                o: k.bind_linear(&scratch.ctx, &b.o.w, &b.o.b, &scratch.x, &unis.o),
                ln2: k.bind5(&ln_p, &scratch.x, &b.ln2.w, &b.ln2.b, &scratch.n, &unis.ln),
                fc1: k.bind_linear(&scratch.n, &b.fc1.w, &b.fc1.b, &scratch.ff, &unis.fc1),
                fc2: k.bind_linear(&scratch.ff, &b.fc2.w, &b.fc2.b, &scratch.x, &unis.fc2),
            })
            .collect();
        // Attention: the three bind groups of the 3-dispatch path, or the one fused
        // `qkv -> ctx` bind group. Neither exists in the other mode.
        let (fallback, flash_bg) = if use_flash {
            let pipe = k
                .flash_attn()
                .map(|(_, p)| p.clone())
                .expect("the plan selected FlashAttention, so the pipeline exists");
            (None, Some(k.bind3(&pipe, &scratch.qkv, &scratch.ctx, &unis.flash)))
        } else {
            let scores = scratch.scores.as_ref().expect("scores is allocated when !use_flash");
            let fb = k.pipes().fallback_pipes();
            let bg = FallbackAttnBg {
                qk: k.bind5(
                    &fb.gemm_strided,
                    &scratch.qkv,
                    &scratch.qkv,
                    &dummy,
                    scores,
                    &unis.attn_qk,
                ),
                sm: k.bind2(&fb.attn_sm, scores, &unis.attn_sm),
                pv: k.bind5(
                    &fb.gemm_n64,
                    scores,
                    &scratch.qkv,
                    &dummy,
                    &scratch.ctx,
                    &unis.attn_pv,
                ),
            };
            (Some(bg), None)
        };
        let shared_bg = SharedBg {
            input_ln: k.bind5(&ln_p, &scratch.res, &input_ln.w, &input_ln.b, &scratch.x, &unis.ln),
            final_ln: k.bind5(&ln_p, &scratch.x, &final_ln.w, &final_ln.b, &scratch.n, &unis.ln),
            embed: k.bind_linear(&scratch.stacked, &embed.w, &embed.b, &scratch.x, &unis.embed),
            rope_qk: k.bind4(&rope_p, &scratch.qkv, &scratch.cos, &scratch.sin, &unis.rope_qk),
            fallback,
            flash: flash_bg,
            proj: k.bind_linear(&scratch.n, &proj.w, &proj.b, &scratch.proj, &unis.proj),
            conv: k.bind3(&col3_p, &scratch.proj, &scratch.conv_col, &unis.conv),
            conv_gemm: k.bind_linear(
                &scratch.conv_col,
                &conv_w,
                &conv_b,
                &scratch.up,
                &unis.conv_gemm,
            ),
            dense: k.bind_linear(&scratch.up, &dense.w, &dense.b, &scratch.proj, &unis.dense),
            outp: k.bind_linear(&scratch.proj, &out.w, &out.b, &scratch.logits, &unis.outp),
        };

        // big enough for the largest per-window window *and* a stacked mel chunk
        let uploader = Uploader::new(
            &k.gpu(),
            (MAX_SEQ * h.max(up * mels) * 4) as u64,
            3,
        );

        if load_prof {
            eprintln!(
                "load: device+pipelines {:.1} ms, weights {:.1} ms, scratch+bind groups {:.1} ms",
                t_device.as_secs_f64() * 1e3,
                (t_weights - t_device).as_secs_f64() * 1e3,
                (t_load.elapsed() - t_weights).as_secs_f64() * 1e3,
            );
        }
        // Persist whatever the pipeline creations above produced, so the next process
        // does not recompile 10 shaders.
        k.gpu().save_pipeline_cache();

        Ok(Self {
            k,
            cfg,
            head_cfg,
            sub: up,
            embed,
            layers,
            scratch,
            unis,
            layer_bg,
            shared_bg,
            uploader,
            readback_logits,
            readback_embed,
            cos_data: rope_cos,
            sin_data: rope_sin,
        })
    }

    pub fn describe(&self) -> String {
        self.k.describe()
    }

    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// The linear GEMM tiers this adapter compiled, widest first. The probes print
    /// it, and `GEMM_EPI_CHECK` iterates it so it only tests tiers that exist here.
    pub fn linear_tiles(&self) -> &[GemmTile] {
        self.k.linear_tiles()
    }

    /// The subgroup width class `ln` and `attn_sm` were generated for.
    pub fn subgroup_mode(&self) -> SubgroupMode {
        self.k.subgroup_mode()
    }

    /// Rows one `attn_sm` workgroup covers for that mode.
    pub fn attn_sm_rows(&self) -> u32 {
        attn_sm_rows_per_wg(self.k.subgroup_mode())
    }

    /// Whether this device runs the fused FlashAttention-2 kernel.
    pub fn uses_flash_attn(&self) -> bool {
        self.k.uses_flash_attn()
    }

    /// The FlashAttention variant and pipeline, when one is active.
    pub fn flash_attn(&self) -> Option<(FlashAttnCfg, &wgpu::ComputePipeline)> {
        self.k.flash_attn()
    }

    /// Which attention path runs and whether the 32 MiB `scores` buffer exists.
    pub fn attn_desc(&self) -> String {
        self.k.attn_desc()
    }

    /// Materialise the 3-dispatch attention path: its three pipelines (unless they
    /// were compiled at startup) and the `[heads, MAX_SEQ, MAX_SEQ]` `scores` buffer
    /// with its bind groups.
    ///
    /// Idempotent, and a no-op when `NEMOTRON_FLASH_ATTN` already selected the
    /// fallback. Only the probes call this — `SM_CHECK`, `ATTN_GEMM_CHECK` and
    /// `ATTN_BENCH` under `NEMOTRON_FLASH_ATTN=off` — which is exactly why production
    /// inference under FlashAttention never allocates the 32 MiB or compiles the three
    /// extra pipelines.
    pub fn ensure_fallback_attn(&mut self) -> Result<()> {
        if self.shared_bg.fallback.is_some() {
            return Ok(());
        }
        let nh = self.cfg.num_attention_heads;
        let n = nh * MAX_SEQ * MAX_SEQ;
        let limit = self.k.gpu().effective_max_binding();
        if (n * 4) as u64 > limit {
            return Err(DiarizationError::Gpu(format!(
                "the 3-dispatch attention path needs a {}-byte `scores` buffer, over the \
                 adapter's effective max binding of {limit} bytes; run with FlashAttention \
                 (NEMOTRON_FLASH_ATTN=auto|on)",
                n * 4
            )));
        }
        self.k.ensure_fallback_attn()?;
        let scores = match &self.scratch.scores {
            Some(b) => b.clone(),
            None => {
                let b = self.k.storage("scores", n);
                self.scratch.scores = Some(b.clone());
                b
            }
        };
        let dummy = self.k.dummy_bias().clone();
        let bg = {
            let fb = self.k.pipes().fallback_pipes();
            FallbackAttnBg {
                qk: self.k.bind5(
                    &fb.gemm_strided,
                    &self.scratch.qkv,
                    &self.scratch.qkv,
                    &dummy,
                    &scores,
                    &self.unis.attn_qk,
                ),
                sm: self.k.bind2(&fb.attn_sm, &scores, &self.unis.attn_sm),
                pv: self.k.bind5(
                    &fb.gemm_n64,
                    &scores,
                    &self.scratch.qkv,
                    &dummy,
                    &self.scratch.ctx,
                    &self.unis.attn_pv,
                ),
            }
        };
        self.shared_bg.fallback = Some(bg);
        Ok(())
    }

    /// The 3-dispatch bind groups; panics if [`Self::ensure_fallback_attn`] was not
    /// called. Every probe calls it first.
    pub(crate) fn fallback_bg(&self) -> &FallbackAttnBg {
        self.shared_bg
            .fallback
            .as_ref()
            .expect("call ensure_fallback_attn before touching the 3-dispatch path")
    }

    /// The three 3-dispatch attention pipelines.
    pub(crate) fn fallback_pipes(&self) -> &FallbackAttnPipes {
        self.k.pipes().fallback_pipes()
    }

    /// The `[heads, MAX_SEQ, MAX_SEQ]` scores buffer.
    pub(crate) fn scores_buf(&self) -> &wgpu::Buffer {
        self.scratch
            .scores
            .as_ref()
            .expect("call ensure_fallback_attn before touching the 3-dispatch path")
    }

    // ---- embedder ----------------------------------------------------------

    /// Whole-recording embedder, kept for callers that want everything at once.
    /// Chunked through [`Self::embed_mel_range`], so it has no length limit either.
    pub fn embed_mel(&mut self, mel: &[f32], num_frames: usize) -> Result<Vec<f32>> {
        let groups = num_frames.div_ceil(self.sub);
        let mut out = Vec::with_capacity(groups * self.cfg.hidden_size);
        for lo in (0..groups).step_by(MAX_SEQ) {
            out.extend_from_slice(
                &self.embed_mel_range(mel, num_frames, lo, (lo + MAX_SEQ).min(groups))?,
            );
        }
        Ok(out)
    }

    /// Encoder groups `lo..hi` only, which is what every caller actually needs.
    ///
    /// The range has to fit `MAX_SEQ` groups, so the whole working set is the
    /// pre-existing `stacked` and `x` scratch — there is no whole-recording buffer
    /// and therefore no length limit on the recording. Bit-identical to the
    /// corresponding slice of the whole-file form: one submit, one GEMM, one
    /// readback, same operands per output row.
    pub fn embed_mel_range(
        &mut self,
        mel: &[f32],
        num_frames: usize,
        lo: usize,
        hi: usize,
    ) -> Result<Vec<f32>> {
        let (sub, mels) = (self.sub, self.cfg.num_mel_bins);
        let h = self.embed.out;
        let groups = hi - lo;
        if groups > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!(
                "embed range {lo}..{hi} is {groups} groups, over MAX_SEQ {MAX_SEQ}"
            )));
        }
        let mut stacked = vec![0.0f32; groups * sub * mels];
        pack_mel_rows(&mut stacked, 0, mel, num_frames, lo, groups, sub, mels);
        self.run_embed(&stacked, groups)?;
        let flat = self
            .k
            .gpu()
            .readback_from_staging_f32(&self.readback_embed, groups * h)?;
        Ok(flat)
    }

    /// Embed several streaming chunks in one GEMM.
    ///
    /// `run_streaming` used to call `embed_mel` once per chunk, i.e. 126 synchronous
    /// GPU round-trips per file for a handful of rows each. Consecutive chunks whose
    /// group counts fit `MAX_SEQ` are packed into one contiguous stack — with the
    /// same zero padding past each chunk's real mel frames that `embed_mel_range`
    /// uses — and come back in one dispatch, one copy and one readback. The rows are
    /// independent, so the result is bit-identical to the per-chunk calls.
    ///
    /// A chunk that is itself longer than `MAX_SEQ` groups falls back to
    /// [`Self::embed_mel`], which already chunks internally.
    pub fn embed_mel_batch(&mut self, chunks: &[Chunk]) -> Result<Vec<Vec<f32>>> {
        let (sub, mels, h) = (self.sub, self.cfg.num_mel_bins, self.cfg.hidden_size);
        let groups_of = |c: &Chunk| c.num_mel_frames.div_ceil(sub);
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        let mut i = 0;
        while i < chunks.len() {
            let first = groups_of(&chunks[i]);
            if first > MAX_SEQ {
                out.push(self.embed_mel(&chunks[i].mel, chunks[i].num_mel_frames)?);
                i += 1;
                continue;
            }
            // Grow the batch while the group budget holds. `MAX_SEQ` is the scratch
            // height, so this is the only packing constraint.
            let mut j = i;
            let mut total = 0usize;
            while j < chunks.len() {
                let g = groups_of(&chunks[j]);
                if g > MAX_SEQ || total + g > MAX_SEQ {
                    break;
                }
                total += g;
                j += 1;
            }
            let mut stacked = vec![0.0f32; total * sub * mels];
            let mut base = 0usize;
            for c in &chunks[i..j] {
                let g = groups_of(c);
                pack_mel_rows(&mut stacked, base, &c.mel, c.num_mel_frames, 0, g, sub, mels);
                base += g;
            }
            self.run_embed(&stacked, total)?;
            let flat = self
                .k
                .gpu()
                .readback_from_staging_f32(&self.readback_embed, total * h)?;
            let mut off = 0usize;
            for c in &chunks[i..j] {
                let g = groups_of(c);
                out.push(flat[off * h..(off + g) * h].to_vec());
                off += g;
            }
            i = j;
        }
        Ok(out)
    }

    /// `stacked [groups, sub*mels] -> x [groups, hidden]`, one submit, then the
    /// encoder output is copied into the persistent readback staging buffer.
    fn run_embed(&mut self, stacked: &[f32], groups: usize) -> Result<()> {
        let h = self.embed.out;
        let inn = self.embed.inn;
        self.k.begin();
        let mut enc = self.k.encoder();
        self.uploader
            .copy(self.k.gpu(), &mut enc, &self.scratch.stacked, stacked)?;
        self.k.write_uniform(&self.unis.embed, groups as u32, h as u32, inn as u32, 0);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k.linear(&mut pass, &self.shared_bg.embed, groups as u32, h as u32, GemmEpilogue::Plain);
        }
        enc.copy_buffer_to_buffer(
            &self.scratch.x,
            0,
            &self.readback_embed,
            0,
            (groups * h * 4) as u64,
        );
        self.k.submit(enc);
        Ok(())
    }
    // ---- tower / head ------------------------------------------------------

    /// Encoder over already-stacked embeddings `[groups, hidden]`.
    pub fn forward_embeds(&mut self, embeds: &[f32], valid: usize) -> Result<Vec<f32>> {
        let seq = embeds.len() / self.cfg.hidden_size;
        if seq == 0 || seq > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!("seq {seq} outside 1..={MAX_SEQ}")));
        }
        self.encode_hidden(embeds, valid)
    }

    /// Encoder + head in one command encoder: only logits come back to the host.
    pub fn forward_window(&mut self, embeds: &[f32], valid: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let (up, ns) = (self.sub, self.head_cfg.num_speakers);
        let seq = embeds.len() / h;
        if seq == 0 || seq > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!("seq {seq} outside 1..={MAX_SEQ}")));
        }
        let mut enc = self.k.encoder();
        self.record_encode(&mut enc, embeds, valid)?;
        self.record_head(&mut enc, seq)?;
        enc.copy_buffer_to_buffer(
            &self.scratch.logits,
            0,
            &self.readback_logits,
            0,
            (seq * up * ns * 4) as u64,
        );
        self.k.submit(enc);
        self.k
            .gpu()
            .readback_from_staging_f32(&self.readback_logits, seq * up * ns)
    }

    fn encode_hidden(&mut self, embeds: &[f32], valid: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let seq = embeds.len() / h;
        let mut enc = self.k.encoder();
        self.record_encode(&mut enc, embeds, valid)?;
        enc.copy_buffer_to_buffer(&self.scratch.n, 0, &self.readback_embed, 0, (seq * h * 4) as u64);
        self.k.submit(enc);
        self.k
            .gpu()
            .readback_from_staging_f32(&self.readback_embed, seq * h)
    }

    /// Record the whole 31-block tower into `enc`.
    ///
    /// Nothing here allocates a bind group or a buffer per window: every bind group
    /// and uniform is prebuilt, and the two RoPE passes reuse `shared_bg.rope_q` /
    /// `rope_k` instead of building 62 bind groups per window.
    fn record_encode(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        embeds: &[f32],
        valid: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let seq = embeds.len() / h;
        if seq == 0 || seq > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!("seq {seq} outside 1..={MAX_SEQ}")));
        }
        let valid = valid.min(seq) as u32;
        let seq_u = seq as u32;
        let h_u = h as u32;
        let nh = self.cfg.num_attention_heads as u32;
        let hd = (h / self.cfg.num_attention_heads) as u32;
        let inter = self.cfg.intermediate_size as u32;
        let tiles = self.k.tiles();

        self.uploader
            .copy(self.k.gpu(), enc, &self.scratch.res, embeds)?;
        self.k.write_uniform(&self.unis.qkv, seq_u, 3 * h_u, h_u, 0);
        self.k.write_uniform(&self.unis.o, seq_u, h_u, h_u, 1);
        self.k.write_uniform(&self.unis.fc1, seq_u, inter, h_u, 1);
        self.k.write_uniform(&self.unis.fc2, seq_u, h_u, inter, 1);
        self.k.write_uniform(&self.unis.ln, h_u, 1e-5f32.to_bits(), 0, 0);
        // One RoPE dispatch for both Q and K (`hidden` is the K block's column
        // offset, `3*hidden` the packed row stride).
        self.k.write_uniform8(&self.unis.rope_qk, [seq_u, nh, hd, h_u, 3 * h_u, 0, 0, 0]);
        let rope_g = Kernels::rope_qk_grid(seq_u, nh, hd);
        let scale = 1.0 / (hd as f32).sqrt();
        // The two attention paths share every operand and every upstream stage; only
        // the middle differs. FlashAttention reads the packed `qkv` in place and
        // writes `ctx` in one dispatch; the fallback is QK -> softmax -> PV with the
        // 32 MiB `scores` matrix in between.
        let flash = self
            .k
            .flash_attn()
            .map(|(fcfg, pipe)| (flash_attn_grid(fcfg, seq_u, nh), pipe.clone()));
        let (qk, pv, sm_g) = match flash {
            Some(_) => {
                self.k.write_uniform8(
                    &self.unis.flash,
                    [seq_u, valid, nh, h_u, scale.to_bits(), 0, 0, 0],
                );
                (None, None, 0)
            }
            None => {
                let sm_g = self.k.attn_softmax_grid(seq_u * nh);
                let (qk, pv) = attn_gemms(seq_u, nh, hd, h_u, tiles);
                self.k.write_uniform_g16(&self.unis.attn_qk, &qk);
                self.k.write_uniform_g16(&self.unis.attn_pv, &pv);
                self.k.write_uniform(
                    &self.unis.attn_sm,
                    seq_u * nh,
                    seq_u,
                    valid,
                    scale.to_bits(),
                );
                (Some(qk), Some(pv), sm_g)
            }
        };

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tower"),
                timestamp_writes: None,
            });
            self.k.ln_rows(&mut pass, &self.shared_bg.input_ln, seq_u);
            for i in 0..self.layers.len() {
                let b = &self.layer_bg[i];
                self.k.ln_rows(&mut pass, &b.ln1, seq_u);
                self.k.linear(&mut pass, &b.qkv, seq_u, 3 * h_u, GemmEpilogue::Plain);
                // One dispatch rotates the Q and K column blocks; V is untouched.
                pass.set_pipeline(&self.k.pipes().rope_qk);
                pass.set_bind_group(0, &self.shared_bg.rope_qk, &[]);
                pass.dispatch_workgroups(rope_g, 1, 1);
                match (&flash, &qk, &pv) {
                    (Some((fg, pipe)), _, _) => {
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(
                            0,
                            self.shared_bg.flash.as_ref().expect("flash bind group"),
                            &[],
                        );
                        pass.dispatch_workgroups(fg.0, fg.1, fg.2);
                    }
                    (None, Some(qk), Some(pv)) => {
                        let fb = self
                            .shared_bg
                            .fallback
                            .as_ref()
                            .expect("3-dispatch attention bind groups");
                        let pipes = self.k.pipes().fallback_pipes();
                        pass.set_pipeline(&pipes.gemm_strided);
                        pass.set_bind_group(0, &fb.qk, &[]);
                        pass.dispatch_workgroups(qk.gx, qk.gy, qk.gz);
                        pass.set_pipeline(&pipes.attn_sm);
                        pass.set_bind_group(0, &fb.sm, &[]);
                        pass.dispatch_workgroups(sm_g, 1, 1);
                        pass.set_pipeline(&pipes.gemm_n64);
                        pass.set_bind_group(0, &fb.pv, &[]);
                        pass.dispatch_workgroups(pv.gx, pv.gy, pv.gz);
                    }
                    _ => unreachable!("one attention path is always configured"),
                }
                // `o` and `fc2` fold the residual in-place: no `add` dispatch and no
                // extra round trip through global memory.
                self.k.linear(&mut pass, &b.o, seq_u, h_u, GemmEpilogue::ResidualAdd);
                self.k.ln_rows(&mut pass, &b.ln2, seq_u);
                self.k.linear(&mut pass, &b.fc1, seq_u, inter, GemmEpilogue::Gelu);
                self.k.linear(&mut pass, &b.fc2, seq_u, h_u, GemmEpilogue::ResidualAdd);
            }
            self.k.ln_rows(&mut pass, &self.shared_bg.final_ln, seq_u);
        }
        if std::env::var("GPU_PROFILE").is_ok() {
            eprintln!("recorded tower seq={seq} valid={valid}");
        }
        Ok(())
    }
    /// Full head: encoder frames -> `(frames * up, num_speakers)` logits.
    pub fn head_forward(&mut self, encoder_out: &[f32], frames: usize) -> Result<Vec<f32>> {
        let (up, ns) = (self.sub, self.head_cfg.num_speakers);
        self.k.gpu().upload_f32(&self.scratch.n, encoder_out);
        let mut enc = self.k.encoder();
        self.record_head(&mut enc, frames)?;
        enc.copy_buffer_to_buffer(
            &self.scratch.logits,
            0,
            &self.readback_logits,
            0,
            (frames * up * ns * 4) as u64,
        );
        let t = std::time::Instant::now();
        self.k.submit(enc);
        let out = self
            .k
            .gpu()
            .readback_from_staging_f32(&self.readback_logits, frames * up * ns)?;
        if std::env::var("HEAD_PROFILE").is_ok() {
            eprintln!(
                "    head frames={frames}: submit+readback {:.1} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(out)
    }

    /// Record the classification head into `enc`: `proj -> sub-pixel conv ->
    /// relu -> dense -> relu -> out_proj`.
    ///
    /// Its uniforms and scratch are disjoint from the tower's, which is what lets
    /// `forward_window` put both in one encoder.
    fn record_head(&mut self, enc: &mut wgpu::CommandEncoder, frames: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        let hh = self.head_cfg.hidden_size;
        let up = self.sub;
        let ns = self.head_cfg.num_speakers;
        if frames == 0 || frames > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!(
                "head frames {frames} outside 1..={MAX_SEQ}"
            )));
        }
        let fu = frames as u32;
        let up_n = fu * up as u32;
        self.k.write_uniform(&self.unis.proj, fu, hh as u32, h as u32, 1);
        // `col3` only reads `frames`/`hh`; the padded constants are written as zero so
        // the prebuilt `shared_bg.conv` needs no per-call uniform rewrite.
        self.k.write_uniform(&self.unis.conv, fu, hh as u32, 0, 0);
        self.k.write_uniform(&self.unis.dense, up_n, hh as u32, hh as u32, 1);
        self.k.write_uniform(&self.unis.outp, up_n, ns as u32, hh as u32, 1);
        self.k.write_uniform(&self.unis.conv_gemm, fu, (hh * up) as u32, (hh * 3) as u32, 1);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("head"),
                timestamp_writes: None,
            });
            self.k.linear(&mut pass, &self.shared_bg.proj, fu, hh as u32, GemmEpilogue::Plain);
            pass.set_pipeline(&self.k.pipes().col3);
            pass.set_bind_group(0, &self.shared_bg.conv, &[]);
            pass.dispatch_workgroups((fu * hh as u32 * 3).div_ceil(256), 1, 1);
            self.k.linear(
                &mut pass,
                &self.shared_bg.conv_gemm,
                fu,
                (hh * up) as u32,
                GemmEpilogue::Relu,
            );
            self.k.linear(&mut pass, &self.shared_bg.dense, up_n, hh as u32, GemmEpilogue::Relu);
            self.k.linear_f32_plain(&mut pass, &self.shared_bg.outp, up_n, ns as u32);
        }
        Ok(())
    }
}

/// Copy `groups` groups of mel frames out of `mel`, starting at group `lo`, into
/// `dst` at group `base`. Frames past the end of the recording stay exactly zero —
/// that padding is load-bearing because it lands in the last encoder group.
#[allow(clippy::too_many_arguments)]
fn pack_mel_rows(
    dst: &mut [f32],
    base: usize,
    mel: &[f32],
    num_frames: usize,
    lo: usize,
    groups: usize,
    sub: usize,
    mels: usize,
) {
    for f in 0..groups * sub {
        let g = lo * sub + f;
        if g < num_frames && (g + 1) * mels <= mel.len() {
            let d = (base * sub + f) * mels;
            dst[d..d + mels].copy_from_slice(&mel[g * mels..(g + 1) * mels]);
        }
    }
}

/// Shared plumbing for every GPU test in this crate.
///
/// There is exactly **one** device lock: `cargo test` runs test functions on
/// separate threads, and two Vulkan devices opened at the same time on this box
/// either fail device creation or wedge the driver. Every test that opens a device
/// — here and in `kernels` — takes [`lock`] first.
#[cfg(test)]
pub(crate) mod testutil {
    use super::device::DeviceSelector;
    use std::path::PathBuf;
    use std::sync::{Mutex, MutexGuard};

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn lock() -> MutexGuard<'static, ()> {
        GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn model_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("Nemotron-3-Diarization")
    }

    /// On Windows the selector is pinned to Vulkan: DX12 hangs on this machine.
    pub(crate) fn test_selector() -> DeviceSelector {
        #[cfg(windows)]
        {
            DeviceSelector::parse("vulkan").expect("vulkan selector")
        }
        #[cfg(not(windows))]
        {
            DeviceSelector::Auto
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil;
    use super::*;

    #[test]
    fn embed_mel_batch_is_bit_identical_to_per_chunk_embed() {
        let _guard = testutil::lock();
        let dir = testutil::model_dir();
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return;
        }
        let (cfg, _proc) = crate::config::load_configs(&dir).expect("configs");
        let w = Weights::load(&dir).expect("weights");
        let mut g = GpuEngine::load_with_device(&cfg, &w, &testutil::test_selector()).expect("gpu engine");
        let mels = cfg.audio_config.num_mel_bins;

        // Group counts: 39, 76, 13, 120 (one packed batch, all with zero padding past
        // their real frames because none is a multiple of the subsampling factor),
        // then 9 x 125 = 1125 groups, which forces a split at MAX_SEQ, then one
        // chunk longer than MAX_SEQ, which must take the `embed_mel` fallback.
        let mut sizes: Vec<usize> = vec![307, 605, 101, 957];
        sizes.extend(std::iter::repeat(1000).take(9));
        sizes.push(10_240);
        let chunks: Vec<Chunk> = sizes
            .iter()
            .enumerate()
            .map(|(k, &n)| {
                let mel: Vec<f32> = (0..n * mels)
                    .map(|i| ((i + k * 7) as f32 * 0.017).sin() * 0.5)
                    .collect();
                Chunk { mel, num_mel_frames: n, lookahead: 0 }
            })
            .collect();

        let batched = g.embed_mel_batch(&chunks).expect("batch embed");
        assert_eq!(batched.len(), chunks.len());

        let mut worst = 0.0f64;
        for (c, got) in chunks.iter().zip(&batched) {
            let single = g.embed_mel(&c.mel, c.num_mel_frames).expect("single embed");
            assert_eq!(got.len(), single.len(), "groups differ for {} frames", c.num_mel_frames);
            for (a, b) in got.iter().zip(&single) {
                worst = worst.max((*a as f64 - *b as f64).abs());
            }
        }
        assert_eq!(worst, 0.0, "batched embed must be bit-identical, maxdiff {worst}");
    }
}
