//! GPU backend: device layer, compute kernels and the engine that drives them.
//!
//! Layout:
//!
//! * [`device`] — wgpu device/queue wrapper, host→device staging ([`Uploader`])
//!   and the blocking device→host readback.
//! * [`kernels`] — pipeline collection ([`Pipes`]) and the dispatch layer
//!   ([`Kernels`]): bind groups, the uniform ring and one method per kernel.
//! * [`gemm_wgsl`] — the GEMM WGSL template generator and wave-tile selection.
//! * [`shaders/*.wgsl`] — the fixed shaders, included with `include_str!`.
//! * [`bench`] — kernel-level benchmark and validation probes (`gpu_check`).
//!
//! [`GpuEngine`] is the production surface: it owns the tower/head weights as
//! GPU buffers plus their bind groups, and offers the whole-window forward the
//! chunk loop calls. The speaker cache stays on the CPU: it is a ranking over a
//! few hundred frames, not a GEMM. Each chunk uploads its encoder window, runs
//! the 31 blocks and the head, and reads the logits back.

pub mod bench;
mod device;
mod gemm_wgsl;
mod kernels;

pub use device::Uploader;
pub use gemm_wgsl::{gemm_bm, gemm_wave_bm, GEMM_BM, GEMM_BN};
pub use kernels::{Kernels, StridedGemm};

use crate::config::{AudioConfig, HeadConfig, ModelConfig};
use crate::error::{DiarizationError, Result};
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
    pub(crate) b: Option<wgpu::Buffer>,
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
    pub(crate) scores: wgpu::Buffer,
}

pub(crate) struct Unis {
    pub(crate) qkv: wgpu::Buffer,
    pub(crate) chk: wgpu::Buffer,
    pub(crate) o: wgpu::Buffer,
    pub(crate) fc1: wgpu::Buffer,
    pub(crate) fc2: wgpu::Buffer,
    pub(crate) ln: wgpu::Buffer,
    pub(crate) gelu: wgpu::Buffer,
    pub(crate) add: wgpu::Buffer,
    pub(crate) rope: wgpu::Buffer,
    pub(crate) rope_k: wgpu::Buffer,
    pub(crate) attn_qk: wgpu::Buffer,
    pub(crate) attn_sm: wgpu::Buffer,
    pub(crate) attn_pv: wgpu::Buffer,
    pub(crate) proj: wgpu::Buffer,
    pub(crate) conv: wgpu::Buffer,
    pub(crate) conv_gemm: wgpu::Buffer,
    pub(crate) dense: wgpu::Buffer,
    pub(crate) outp: wgpu::Buffer,
    pub(crate) relu: wgpu::Buffer,
}

pub(crate) struct LayerBg {
    pub(crate) ln1: wgpu::BindGroup,
    pub(crate) qkv: wgpu::BindGroup,
    pub(crate) o: wgpu::BindGroup,
    /// `o` and `fc2` are the two `n == hidden` GEMMs, and those are the only ones
    /// `gemm_wave_bm` ever re-tiles. A bind group is *exclusive* to the pipeline
    /// it was built from (wgpu rejects a mismatch with "Exclusive pipelines
    /// don't match"), so the 64x128 instantiation needs its own copies.
    pub(crate) o_m64: wgpu::BindGroup,
    pub(crate) ln2: wgpu::BindGroup,
    pub(crate) fc1: wgpu::BindGroup,
    pub(crate) fc2: wgpu::BindGroup,
    pub(crate) fc2_m64: wgpu::BindGroup,
}

pub(crate) struct SharedBg {
    pub(crate) input_ln: wgpu::BindGroup,
    pub(crate) final_ln: wgpu::BindGroup,
    pub(crate) rope_q: wgpu::BindGroup,
    pub(crate) rope_k: wgpu::BindGroup,
    pub(crate) attn_qk: wgpu::BindGroup,
    pub(crate) attn_sm: wgpu::BindGroup,
    pub(crate) attn_pv: wgpu::BindGroup,
    pub(crate) gelu: wgpu::BindGroup,
    pub(crate) add: wgpu::BindGroup,
    pub(crate) proj: wgpu::BindGroup,
    pub(crate) conv: wgpu::BindGroup,
    pub(crate) conv_gemm: wgpu::BindGroup,
    pub(crate) relu_up: wgpu::BindGroup,
    pub(crate) dense: wgpu::BindGroup,
    pub(crate) relu_d: wgpu::BindGroup,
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
pub(crate) fn attn_gemms(seq: u32, heads: u32, hd: u32, hidden: u32) -> (StridedGemm, StridedGemm) {
    let tiles = seq.div_ceil(128);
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
        gx: tiles,
        gy: tiles,
        gz: heads,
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
        gx: 1,
        gy: seq.div_ceil(GEMM_BM),
        gz: heads,
    };
    (qk, pv)
}

pub struct GpuEngine {
    pub(crate) k: Kernels,
    pub(crate) cfg: AudioConfig,
    pub(crate) head_cfg: HeadConfig,
    pub(crate) sub: usize,
    pub(crate) embed: Linear,
    pub(crate) input_ln: Ln,
    pub(crate) layers: Vec<GpuBlock>,
    pub(crate) final_ln: Ln,
    pub(crate) proj: Linear,
    pub(crate) conv_w: wgpu::Buffer,
    pub(crate) conv_b: wgpu::Buffer,
    pub(crate) dense: Linear,
    pub(crate) out: Linear,
    pub(crate) scratch: Scratch,
    pub(crate) unis: Unis,
    pub(crate) layer_bg: Vec<LayerBg>,
    pub(crate) shared_bg: SharedBg,
    /// Persistent host-to-device staging for the per-window encoder input.
    pub(crate) uploader: Uploader,
    pub(crate) cos_data: Vec<f32>,
    pub(crate) sin_data: Vec<f32>,
}


impl GpuEngine {
    pub fn load(model: &ModelConfig, w: &Weights) -> Result<Self> {
        let k = Kernels::new()?;
        let cfg = model.audio_config.clone();
        let head_cfg = model.head_config.clone();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hh = head_cfg.hidden_size;
        let up = cfg.subsampling_factor;
        let ns = head_cfg.num_speakers;
        let kv = cfg.num_key_value_heads;
        let hd = h / cfg.num_attention_heads;

        let lin = |k: &Kernels, name: &str, out: usize, inn: usize, bias: Option<&str>| -> Result<Linear> {
            let wbuf = k.upload_new(name, w.tensor(name, &[out, inn])?);
            let b = match bias {
                Some(bn) => Some(k.upload_new(bn, w.tensor(bn, &[out])?)),
                None => None,
            };
            Ok(Linear { w: wbuf, b, out, inn })
        };
        // Q, K and V are independent, so concatenate the three `[out, inn]` weights
        // into one `[3*out, inn]` buffer and let a single GEMM produce all three.
        // `out` is the same for all three because this model is MHA, not GQA
        // (`num_key_value_heads == num_attention_heads`); the shape check inside
        // `tensor` is what keeps that assumption honest.
        let lin3 = |k: &Kernels, pfx: &str, out: usize, inn: usize| -> Result<Linear> {
            let mut data = vec![0f32; 3 * out * inn];
            for (i, which) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                let name = format!("{pfx}.self_attn.{which}.weight");
                let t = w.tensor(&name, &[out, inn])?;
                data[i * out * inn..(i + 1) * out * inn].copy_from_slice(t);
            }
            Ok(Linear {
                w: k.upload_new(&format!("{pfx}.self_attn.qkv"), &data),
                b: None,
                out: 3 * out,
                inn,
            })
        };
        let ln = |k: &Kernels, prefix: &str| -> Result<Ln> {
            Ok(Ln {
                w: k.upload_new(&format!("{prefix}.weight"), w.tensor(&format!("{prefix}.weight"), &[h])?),
                b: k.upload_new(&format!("{prefix}.bias"), w.tensor(&format!("{prefix}.bias"), &[h])?),
            })
        };

        let embed = lin(
            &k,
            &format!("{P}.embedder.projection.weight"),
            h,
            cfg.subsampling_factor * cfg.num_mel_bins,
            None,
        )?;
        let input_ln = ln(&k, &format!("{P}.input_layer_norm"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let b = format!("{P}.layers.{i}");
            layers.push(GpuBlock {
                ln1: ln(&k, &format!("{b}.layer_norm1"))?,
                qkv: lin3(&k, &b, kv * hd, h)?,
                o: lin(
                    &k,
                    &format!("{b}.self_attn.o_proj.weight"),
                    h,
                    h,
                    Some(&format!("{b}.self_attn.o_proj.bias")),
                )?,
                ln2: ln(&k, &format!("{b}.layer_norm2"))?,
                fc1: lin(
                    &k,
                    &format!("{b}.mlp.fc1.weight"),
                    inter,
                    h,
                    Some(&format!("{b}.mlp.fc1.bias")),
                )?,
                fc2: lin(
                    &k,
                    &format!("{b}.mlp.fc2.weight"),
                    h,
                    inter,
                    Some(&format!("{b}.mlp.fc2.bias")),
                )?,
            });
        }
        let final_ln = ln(&k, &format!("{P}.layer_norm"))?;
        let proj = lin(&k, "model.proj.weight", hh, h, Some("model.proj.bias"))?;
        let conv_w = k.upload_new(
            "model.upsampler.conv.weight",
            w.tensor("model.upsampler.conv.weight", &[hh * up, hh, 3])?,
        );
        let conv_b = k.upload_new(
            "model.upsampler.conv.bias",
            w.tensor("model.upsampler.conv.bias", &[hh * up])?,
        );
        let dense = lin(&k, "classifier.dense.weight", hh, hh, Some("classifier.dense.bias"))?;
        let out = lin(
            &k,
            "classifier.out_proj.weight",
            ns,
            hh,
            Some("classifier.out_proj.bias"),
        )?;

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
            stacked: k.storage("stacked", MAX_SEQ * cfg.subsampling_factor * cfg.num_mel_bins),
            scores: k.storage("scores", cfg.num_attention_heads * MAX_SEQ * MAX_SEQ),
            conv_col: k.storage("conv_col", MAX_SEQ * head_cfg.hidden_size * 3),
        };

        let hd = h / cfg.num_attention_heads;
        let (rope_cos, rope_sin) = rope_tables(MAX_SEQ, hd, cfg.rope_parameters.rope_theta);
        k.gpu().upload_f32(&scratch.cos, &rope_cos);
        k.gpu().upload_f32(&scratch.sin, &rope_sin);

        let unis = Unis {
            qkv: k.make_uniform("u_qkv"),
            chk: k.make_uniform("u_chk"),
            o: k.make_uniform("u_o"),
            fc1: k.make_uniform("u_fc1"),
            fc2: k.make_uniform("u_fc2"),
            ln: k.make_uniform("u_ln"),
            gelu: k.make_uniform("u_gelu"),
            add: k.make_uniform("u_add"),
            rope: k.make_uniform32("u_rope"),
            rope_k: k.make_uniform32("u_rope_k"),
            attn_qk: k.make_uniform64("u_attn_qk"),
            attn_sm: k.make_uniform("u_attn_sm"),
            attn_pv: k.make_uniform64("u_attn_pv"),
            proj: k.make_uniform("u_proj"),
            conv: k.make_uniform("u_conv"),
            conv_gemm: k.make_uniform("u_conv_gemm"),
            dense: k.make_uniform("u_dense"),
            outp: k.make_uniform("u_out"),
            relu: k.make_uniform("u_relu"),
        };
        let dummy = k.dummy_bias().clone();
        let gemm_p = k.pipes().gemm.clone();
        // Bind groups are exclusive to their pipeline, so the 64x128
        // instantiation needs its own copies of the two bind groups it may run.
        let gemm_m64_p = k.pipes().gemm_m64.clone();
        let ln_p = k.pipes().ln.clone();
        let unary_p = k.pipes().unary.clone();
        let rope_p = k.pipes().rope.clone();
        let col3_p = k.pipes().col3.clone();
        let layer_bg: Vec<LayerBg> = layers
            .iter()
            .map(|b| LayerBg {
                ln1: k.bind5(&ln_p, &scratch.x, &b.ln1.w, &b.ln1.b, &scratch.n, &unis.ln),
                qkv: k.bind5(&gemm_p, &scratch.n, &b.qkv.w, &dummy, &scratch.qkv, &unis.qkv),
                o: k.bind5(
                    &gemm_p,
                    &scratch.ctx,
                    &b.o.w,
                    b.o.b.as_ref().unwrap(),
                    &scratch.n,
                    &unis.o,
                ),
                o_m64: k.bind5(
                    &gemm_m64_p,
                    &scratch.ctx,
                    &b.o.w,
                    b.o.b.as_ref().unwrap(),
                    &scratch.n,
                    &unis.o,
                ),
                ln2: k.bind5(&ln_p, &scratch.x, &b.ln2.w, &b.ln2.b, &scratch.n, &unis.ln),
                fc1: k.bind5(
                    &gemm_p,
                    &scratch.n,
                    &b.fc1.w,
                    b.fc1.b.as_ref().unwrap(),
                    &scratch.ff,
                    &unis.fc1,
                ),
                fc2: k.bind5(
                    &gemm_p,
                    &scratch.ff,
                    &b.fc2.w,
                    b.fc2.b.as_ref().unwrap(),
                    &scratch.n,
                    &unis.fc2,
                ),
                fc2_m64: k.bind5(
                    &gemm_m64_p,
                    &scratch.ff,
                    &b.fc2.w,
                    b.fc2.b.as_ref().unwrap(),
                    &scratch.n,
                    &unis.fc2,
                ),
            })
            .collect();
        let gemm_m64_p = k.pipes().gemm_m64.clone();
        let shared_bg = SharedBg {
            input_ln: k.bind5(&ln_p, &scratch.res, &input_ln.w, &input_ln.b, &scratch.x, &unis.ln),
            final_ln: k.bind5(&ln_p, &scratch.x, &final_ln.w, &final_ln.b, &scratch.n, &unis.ln),
            rope_q: k.bind4(&rope_p, &scratch.qkv, &scratch.cos, &scratch.sin, &unis.rope),
            rope_k: k.bind4(&rope_p, &scratch.qkv, &scratch.cos, &scratch.sin, &unis.rope_k),
            attn_qk: k.bind5(
                &k.pipes().gemm_strided.clone(),
                &scratch.qkv,
                &scratch.qkv,
                &dummy,
                &scratch.scores,
                &unis.attn_qk,
            ),
            attn_sm: k.bind2(&k.pipes().attn_sm.clone(), &scratch.scores, &unis.attn_sm),
            attn_pv: k.bind5(
                &k.pipes().gemm_n64.clone(),
                &scratch.scores,
                &scratch.qkv,
                &dummy,
                &scratch.ctx,
                &unis.attn_pv,
            ),
            gelu: k.bind2(&unary_p, &scratch.ff, &unis.gelu),
            add: k.bind_add(&scratch.x, &scratch.n, &unis.add),
            proj: k.bind5(
                &gemm_p,
                &scratch.n,
                &proj.w,
                proj.b.as_ref().unwrap(),
                &scratch.proj,
                &unis.proj,
            ),
            conv: k.bind3(&col3_p, &scratch.proj, &scratch.conv_col, &unis.conv),
            conv_gemm: k.bind5(
                &gemm_p,
                &scratch.conv_col,
                &conv_w,
                &conv_b,
                &scratch.up,
                &unis.conv_gemm,
            ),
            relu_up: k.bind2(&unary_p, &scratch.up, &unis.relu),
            dense: k.bind5(
                &gemm_p,
                &scratch.up,
                &dense.w,
                dense.b.as_ref().unwrap(),
                &scratch.proj,
                &unis.dense,
            ),
            relu_d: k.bind2(&unary_p, &scratch.proj, &unis.relu),
            outp: k.bind5(
                &gemm_p,
                &scratch.proj,
                &out.w,
                out.b.as_ref().unwrap(),
                &scratch.logits,
                &unis.outp,
            ),
        };

        // big enough for the largest per-window window *and* a stacked mel chunk
        let uploader = Uploader::new(
            &k.gpu(),
            (MAX_SEQ * h.max(cfg.subsampling_factor * cfg.num_mel_bins) * 4) as u64,
            3,
        );

        Ok(Self {
            k,
            cfg,
            head_cfg,
            sub: up,
            embed,
            input_ln,
            layers,
            final_ln,
            proj,
            conv_w,
            conv_b,
            dense,
            out,
            scratch,
            unis,
            layer_bg,
            shared_bg,
            uploader,
            cos_data: rope_cos,
            sin_data: rope_sin,
        })
    }

    pub fn describe(&self) -> String {
        self.k.describe()
    }

    /// Isolated GEMM throughput for the encoder's `seq x 512 x 512` shape.
    /// Spin the GPU for ~2 s before returning, so the next measurement is not taken
    /// on the clock ramp. Measured with `nvidia-smi`: idle sits at 139 MHz (P8) and
    /// takes ~1.5 s to reach the 1721 MHz steady state, which is longer than a whole
    /// short benchmark -- that is what made a cold run look like a real speedup once.
    /// Embedder on the GPU: stack `subsampling_factor` log-mel frames and project
    /// to `hidden`. Done in `MAX_SEQ`-frame chunks because a whole recording can have
    /// more encoder groups than the scratch buffers hold.
    ///
    /// On the CPU this was ~50 ms of the offline run for 1.3 GFLOP; the same GEMM is
    /// about 2 ms here.
    /// Whole-recording embedder, kept for callers that want everything at once.
    /// Chunked through [`Self::embed_mel_range`], so it has no length limit either.
    pub fn embed_mel(&mut self, mel: &[f32], num_frames: usize) -> Result<Vec<f32>> {
        let groups = num_frames.div_ceil(self.sub);
        let mut out = Vec::with_capacity(groups * self.cfg.hidden_size);
        for lo in (0..groups).step_by(MAX_SEQ) {
            out.extend_from_slice(&self.embed_mel_range(mel, num_frames, lo, (lo + MAX_SEQ).min(groups))?);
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
        let h = self.cfg.hidden_size;
        let groups = hi - lo;
        if groups > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!(
                "embed range {lo}..{hi} is {groups} groups, over MAX_SEQ {MAX_SEQ}"
            )));
        }
        let mut stacked = vec![0.0f32; groups * sub * mels];
        for f in 0..groups * sub {
            let g = lo * sub + f;
            let src = g * mels;
            // frames past the end of the recording stay zero; that padding is
            // load-bearing because it lands in the last group
            if g < num_frames && src + mels <= num_frames * mels {
                stacked[f * mels..f * mels + mels].copy_from_slice(&mel[src..src + mels]);
            }
        }
        self.k.begin();
        let mut enc = self.k.encoder();
        self.uploader
            .copy(self.k.gpu(), &mut enc, &self.scratch.stacked, &stacked)?;
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k.gemm(
                &mut pass,
                &self.scratch.stacked,
                &self.embed.w,
                None,
                &self.scratch.x,
                groups as u32,
                h as u32,
                (sub * mels) as u32,
            );
        }
        self.k.submit(enc);
        self.k.gpu().readback_f32(&self.scratch.x, groups * h)
    }

    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// Encoder over already-stacked embeddings `[groups, hidden]`.
    pub fn forward_embeds(&mut self, embeds: &[f32], valid: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let seq = embeds.len() / h;
        if seq == 0 || seq > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!("seq {seq} outside 1..={MAX_SEQ}")));
        }
        self.encode_hidden(embeds, valid)
    }

    /// Encoder + head in one compute pass; only logits come back to the host.
    pub fn forward_window(&mut self, embeds: &[f32], valid: usize) -> Result<Vec<f32>> {
        let seq = embeds.len() / self.cfg.hidden_size;
        self.encode_on_gpu(embeds, valid)?;
        self.head_on_gpu(seq, true)
    }

    fn encode_hidden(&mut self, embeds: &[f32], valid: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let seq = embeds.len() / h;
        self.encode_on_gpu(embeds, valid)?;
        self.k.gpu().readback_f32(&self.scratch.n, seq * h)
    }

    fn encode_on_gpu(&mut self, embeds: &[f32], valid: usize) -> Result<()> {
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

        let t_up = std::time::Instant::now();
        let mut enc = self.k.encoder();
        self.uploader.copy(self.k.gpu(), &mut enc, &self.scratch.res, embeds)?;
        let up_ms = t_up.elapsed().as_secs_f64() * 1e3;
        self.k.write_uniform(&self.unis.qkv, seq_u, 3 * h_u, h_u, 0);
        self.k.write_uniform(&self.unis.o, seq_u, h_u, h_u, 1);
        self.k.write_uniform(&self.unis.fc1, seq_u, inter, h_u, 1);
        self.k.write_uniform(&self.unis.fc2, seq_u, h_u, inter, 1);
        self.k.write_uniform(&self.unis.ln, h_u, 1e-5f32.to_bits(), 0, 0);
        self.k.write_uniform(&self.unis.gelu, seq_u * inter, 0, 0, 0);
        self.k.write_uniform(&self.unis.add, seq_u * h_u, 0, 0, 0);
        self.k.write_uniform6(&self.unis.rope, seq_u, nh, hd, 0, 3 * h_u);
        self.k.write_uniform6(&self.unis.rope_k, seq_u, nh, hd, h_u, 3 * h_u);

        let gx = h_u.div_ceil(GEMM_BN);
        let gx_qkv = (3 * h_u).div_ceil(GEMM_BN);
        // Must track the *pipeline's* row tile, not the compile-time constant: the
        // shared `gemm_p` pipeline is the 64-row instantiation under GEMM_BM=64,
        // and dispatching a 128-row grid against it silently computes only the
        // first half of every tile. GEMM_CHECK does not reach this path, so the
        // frame-level check is what catches it.
        let gy = seq_u.div_ceil(gemm_bm());
        let gx_fc1 = inter.div_ceil(GEMM_BN);
        let gx_fc2 = h_u.div_ceil(GEMM_BN);
        // `o` and `fc2` both have `n == hidden == 512`, which is the one shape
        // whose tile count (`4 * gy`) is *not* already a multiple of the 12
        // resident slots at most `gy` the streaming modes reach. `gemm_wave_bm`
        // returns the row tile *and* the pipeline together, so the grid can never
        // disagree with the instantiation that runs it -- the failure mode of the
        // sixth round's `GEMM_BM` was exactly a 128-row grid against a 64-row
        // pipeline, which computes the first half of every tile and still returns
        // plausible logits. Pipeline and `gy` are bound in one tuple for that
        // reason, not for style.
        let bm_o = gemm_wave_bm(seq_u, h_u);
        let bm_fc2 = gemm_wave_bm(seq_u, h_u);
        let (gemm_o_p, gy_o) = if bm_o == GEMM_BM {
            (self.k.pipes().gemm.clone(), seq_u.div_ceil(GEMM_BM))
        } else {
            (self.k.pipes().gemm_m64.clone(), seq_u.div_ceil(bm_o))
        };
        let (gemm_fc2_p, gy_fc2) = if bm_fc2 == GEMM_BM {
            (self.k.pipes().gemm.clone(), seq_u.div_ceil(GEMM_BM))
        } else {
            (self.k.pipes().gemm_m64.clone(), seq_u.div_ceil(bm_fc2))
        };
        let _ = (&bm_o, &bm_fc2);

        let t_rec = std::time::Instant::now();
        let uni_ms = t_rec.duration_since(t_up).as_secs_f64() * 1e3 - up_ms;
        let (scratch_cos, scratch_sin) = (self.scratch.cos.clone(), self.scratch.sin.clone());
        let scratch_qkv = self.scratch.qkv.clone();
        #[allow(unused_mut)]
        let ln_p = self.k.pipes().ln.clone();
        let gemm_p = self.k.pipes().gemm.clone();
        let qk_p = self.k.pipes().gemm_strided.clone();
        let pv_p = self.k.pipes().gemm_n64.clone();
        let sm_p = self.k.pipes().attn_sm.clone();
        let add_p = self.k.pipes().add.clone();
        let unary_p = self.k.pipes().unary.clone();
        let (qk, pv) = attn_gemms(seq_u, nh, hd, h_u);
        self.k.write_uniform_g16(&self.unis.attn_qk, &qk);
        self.k.write_uniform_g16(&self.unis.attn_pv, &pv);
        self.k
            .write_uniform(&self.unis.attn_sm, seq_u * nh, seq_u, valid, (1.0 / (hd as f32).sqrt()).to_bits());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tower"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ln_p);
            pass.set_bind_group(0, &self.shared_bg.input_ln, &[]);
            pass.dispatch_workgroups(seq_u, 1, 1);
            for i in 0..self.layer_bg.len() {
                let b = &self.layer_bg[i];
                pass.set_pipeline(&ln_p);
                pass.set_bind_group(0, &b.ln1, &[]);
                pass.dispatch_workgroups(seq_u, 1, 1);
                pass.set_pipeline(&gemm_p);
                pass.set_bind_group(0, &b.qkv, &[]);
                pass.dispatch_workgroups(gx_qkv, gy, 1);
                self.k.rope(&mut pass, &scratch_qkv, &scratch_cos, &scratch_sin, seq_u, nh, hd, 0, 3 * h_u);
                self.k.rope(
                    &mut pass,
                    &scratch_qkv,
                    &scratch_cos,
                    &scratch_sin,
                    seq_u,
                    nh,
                    hd,
                    h_u,
                    3 * h_u,
                );
                pass.set_pipeline(&qk_p);
                pass.set_bind_group(0, &self.shared_bg.attn_qk, &[]);
                pass.dispatch_workgroups(qk.gx, qk.gy, qk.gz);
                pass.set_pipeline(&sm_p);
                pass.set_bind_group(0, &self.shared_bg.attn_sm, &[]);
                pass.dispatch_workgroups((seq_u * nh).div_ceil(8), 1, 1);
                pass.set_pipeline(&pv_p);
                pass.set_bind_group(0, &self.shared_bg.attn_pv, &[]);
                pass.dispatch_workgroups(pv.gx, pv.gy, pv.gz);
                pass.set_pipeline(&gemm_o_p);
                if bm_o == GEMM_BM {
                    pass.set_bind_group(0, &b.o, &[]);
                } else {
                    pass.set_bind_group(0, &b.o_m64, &[]);
                }
                pass.dispatch_workgroups(gx, gy_o, 1);
                pass.set_pipeline(&add_p);
                pass.set_bind_group(0, &self.shared_bg.add, &[]);
                pass.dispatch_workgroups((seq_u * h_u).div_ceil(256), 1, 1);

                pass.set_pipeline(&ln_p);
                pass.set_bind_group(0, &b.ln2, &[]);
                pass.dispatch_workgroups(seq_u, 1, 1);
                pass.set_pipeline(&gemm_p);
                pass.set_bind_group(0, &b.fc1, &[]);
                pass.dispatch_workgroups(gx_fc1, gy, 1);
                pass.set_pipeline(&unary_p);
                pass.set_bind_group(0, &self.shared_bg.gelu, &[]);
                pass.dispatch_workgroups((seq_u * inter).div_ceil(256), 1, 1);
                pass.set_pipeline(&gemm_fc2_p);
                if bm_fc2 == GEMM_BM {
                    pass.set_bind_group(0, &b.fc2, &[]);
                } else {
                    pass.set_bind_group(0, &b.fc2_m64, &[]);
                }
                pass.dispatch_workgroups(gx_fc2, gy_fc2, 1);
                pass.set_pipeline(&add_p);
                pass.set_bind_group(0, &self.shared_bg.add, &[]);
                pass.dispatch_workgroups((seq_u * h_u).div_ceil(256), 1, 1);
            }
            pass.set_pipeline(&ln_p);
            pass.set_bind_group(0, &self.shared_bg.final_ln, &[]);
            pass.dispatch_workgroups(seq_u, 1, 1);
        }
        let rec_ms = t_rec.elapsed().as_secs_f64() * 1e3;
        let t_sub = std::time::Instant::now();
        self.k.submit(enc);
        let sub_ms = t_sub.elapsed().as_secs_f64() * 1e3;
        if std::env::var("GPU_PROFILE").is_ok() {
            let t_gpu = std::time::Instant::now();
            let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "profile seq={seq} valid={valid}: upload {up_ms:.1} ms, uniforms {uni_ms:.1} ms, \
                 record {rec_ms:.1} ms, submit {sub_ms:.1} ms, poll {gpu_ms:.1} ms"
            );
        }
        Ok(())
    }

    /// Full head: encoder frames -> `(frames * up, num_speakers)` logits.
    pub fn head_forward(&mut self, encoder_out: &[f32], frames: usize) -> Result<Vec<f32>> {
        let x = self.scratch.n.clone();
        self.k.gpu().upload_f32(&x, encoder_out);
        self.head_on_gpu(frames, false)
    }

    fn head_on_gpu(&mut self, frames: usize, _from_device: bool) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let hh = self.head_cfg.hidden_size;
        let up = self.sub;
        let ns = self.head_cfg.num_speakers;
        if frames == 0 || frames > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!("head frames {frames} outside 1..={MAX_SEQ}")));
        }
        let fu = frames as u32;
        let up_n = fu * up as u32;
        self.k.write_uniform(&self.unis.proj, fu, hh as u32, h as u32, 1);
        self.k.write_uniform(&self.unis.conv, fu, hh as u32, (hh * up) as u32, 0);
        self.k.write_uniform(&self.unis.relu, up_n * hh as u32, 1, 0, 0);
        self.k.write_uniform(&self.unis.dense, up_n, hh as u32, hh as u32, 1);
        self.k.write_uniform(&self.unis.outp, up_n, ns as u32, hh as u32, 1);

        let gemm_p = self.k.pipes().gemm.clone();
        self.k.write_uniform(&self.unis.conv_gemm, fu, (hh * up) as u32, (hh * 3) as u32, 1);
        let unary_p = self.k.pipes().unary.clone();
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("head"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gemm_p);
            pass.set_bind_group(0, &self.shared_bg.proj, &[]);
            pass.dispatch_workgroups((hh as u32).div_ceil(GEMM_BN), fu.div_ceil(gemm_bm()), 1);
            self.k.col3(&mut pass, &self.scratch.proj, &self.scratch.conv_col, fu, hh as u32);
            pass.set_pipeline(&gemm_p);
            pass.set_bind_group(0, &self.shared_bg.conv_gemm, &[]);
            pass.dispatch_workgroups(
                (hh * up) as u32 / GEMM_BN,
                fu.div_ceil(gemm_bm()),
                1,
            );
            pass.set_pipeline(&unary_p);
            pass.set_bind_group(0, &self.shared_bg.relu_up, &[]);
            pass.dispatch_workgroups((up_n * hh as u32).div_ceil(256), 1, 1);
            pass.set_pipeline(&gemm_p);
            pass.set_bind_group(0, &self.shared_bg.dense, &[]);
            pass.dispatch_workgroups((hh as u32).div_ceil(GEMM_BN), up_n.div_ceil(gemm_bm()), 1);
            pass.set_pipeline(&unary_p);
            pass.set_bind_group(0, &self.shared_bg.relu_d, &[]);
            pass.dispatch_workgroups((up_n * hh as u32).div_ceil(256), 1, 1);
            pass.set_pipeline(&gemm_p);
            pass.set_bind_group(0, &self.shared_bg.outp, &[]);
            pass.dispatch_workgroups((ns as u32).div_ceil(GEMM_BN), up_n.div_ceil(gemm_bm()), 1);
        }
        let t = std::time::Instant::now();
        self.k.submit(enc);
        let t_submit = t.elapsed().as_secs_f64() * 1e3;
        let out = self.k.gpu().readback_f32(&self.scratch.logits, frames * up * ns);
        if std::env::var("HEAD_PROFILE").is_ok() {
            eprintln!(
                "    head frames={frames} up_n={up_n}: submit {t_submit:.1} ms, \
                 readback {:.1} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        out
    }

    /// Embedder: stacked log-mel `[groups, sub * n_mels]` -> `[groups, hidden]`.
    pub fn embed(&mut self, stacked: &[f32], groups: usize) -> Result<Vec<f32>> {
        let inn = self.embed.inn;
        let h = self.cfg.hidden_size;
        if groups > MAX_SEQ {
            return Err(DiarizationError::Gpu(format!("embed groups {groups} > {MAX_SEQ}")));
        }
        let stacked_b = self.scratch.stacked.clone();
        let x = self.scratch.x.clone();
        let w = self.embed.w.clone();
        self.k.gpu().upload_f32(&stacked_b, stacked);
        self.k.begin();
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("embed"),
                timestamp_writes: None,
            });
            self.k.gemm(&mut pass, &stacked_b, &w, None, &x, groups as u32, h as u32, inn as u32);
        }
        self.k.submit(enc);
        self.k.gpu().readback_f32(&x, groups * h)
    }
}
