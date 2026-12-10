//! Compute-kernel dispatch: pipelines, bind groups, uniform ring.
//!
//! [`Kernels`] owns the device and every pipeline, and hands out bind groups plus
//! uniform slots from a per-encoder ring so several dispatches can share one command
//! buffer without stomping each other's uniforms.
//!
//! The GEMM tile shapes are **not** compile-time constants here. The linear layers
//! ask [`super::gemm_wgsl::select_linear_tiles`] which tiers the adapter's
//! workgroup-storage limit can hold and publish the result as [`Pipes::linear_tiles`];
//! every dispatch grid divides by the tile it is about to run, because a grid that
//! disagrees with the instantiation computes only part of every output tile and still
//! returns plausible numbers. The strided attention pair keeps its own selection.
//!
//! Two families are conditional on the hardware, and both are decided once at
//! startup so nothing is re-decided per window:
//!
//! * **attention** — [`super::flash_attn_wgsl::select_flash_attn`] picks the fused
//!   FlashAttention-2 kernel or the 3-dispatch path. When FlashAttention runs, the
//!   three fallback pipelines (`QK`, softmax, `PV`) are **not compiled** and are
//!   created on demand by [`Kernels::ensure_fallback_attn`], which is what the
//!   probes and the kernel tests call. Production never pays for them.
//! * **linear GEMM width** — `NEMOTRON_F16_KERNEL=on` on an f16-capable adapter
//!   compiles the `SHADER_F16` staging variant of the linear family, plus one f32
//!   `Plain` pipeline held back for the classifier's `out_proj`.

use super::device::{DeviceSelector, Gpu, SubgroupMode};
use super::flash_attn_wgsl::{
    flash_attn_wgsl, select_flash_attn, FlashAttnCfg, FlashAttnOverride, FlashAttnPlan,
};
use super::gemm_wgsl::{
    gemm_tile_override, gemm_wgsl_cfg, linear_gemm_wgsl, pick_linear_tile,
    select_linear_tiles_for, select_strided_gemm_config, GemmEpilogue, GemmTile, LinearGemmConfig,
};
use super::row_ops_wgsl::{attn_sm_rows_per_wg, attn_sm_wgsl, ln_wgsl};
use crate::error::Result;

const ROPE_QK_WGSL: &str = include_str!("shaders/rope_qk.wgsl");
/// GPU-side `[N, K] -> [K, N_pad]` weight pre-transpose, run once per weight at load.
const TRANSPOSE_WGSL: &str = include_str!("shaders/transpose.wgsl");
/// im2col for the head's kernel-3 sub-pixel conv: `A[t, ic*3 + j] = X[t-1+j, ic]`,
/// laid out to match `conv.weight` stored as `[hh*up, hh, 3]` so the conv becomes a
/// plain `[frames, hh*3, hh*up]` GEMM. The naive per-output-channel kernel this
/// replaces re-read the input once per output channel — about 2.4 GB of loads per
/// window — and was the single most expensive thing in the classification head.
const COL3_WGSL: &str = include_str!("shaders/col3.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct U4 {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

/// Uniform for the strided GEMM: `C[m,n] = A[m,k] @ W[n,k]^T` with every operand
/// carrying its own row stride, column stride and base. `*_zs` is added to the
/// base scaled by `workgroup_id.z`, so one dispatch can cover a whole batch — the
/// attention passes put the head index there instead of looping 8 times.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct G16 {
    m: u32,
    n: u32,
    k: u32,
    a_rs: u32,
    a_base: u32,
    a_cs: u32,
    a_zs: u32,
    w_rs: u32,
    w_base: u32,
    w_cs: u32,
    w_zs: u32,
    c_rs: u32,
    c_base: u32,
    c_zs: u32,
    flags: u32,
    _pad: u32,
}

/// Argument bundle for one strided GEMM dispatch.
#[derive(Clone, Copy)]
pub struct StridedGemm {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_rs: u32,
    pub a_base: u32,
    pub a_cs: u32,
    pub a_zs: u32,
    pub w_rs: u32,
    pub w_base: u32,
    pub w_cs: u32,
    pub w_zs: u32,
    pub c_rs: u32,
    pub c_base: u32,
    pub c_zs: u32,
    pub gx: u32,
    pub gy: u32,
    pub gz: u32,
}

/// The attention geometry the FlashAttention / 3-dispatch decision needs.
///
/// `scores_bytes` is the `[heads, MAX_SEQ, MAX_SEQ]` f32 buffer the 3-dispatch path
/// allocates (32 MiB at `heads = 8`), which is what decides whether that path can run
/// at all on a small-binding adapter *and* what the fused kernel makes unnecessary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnShape {
    pub heads: u32,
    pub head_dim: u32,
    pub scores_bytes: u64,
}

impl AttnShape {
    /// The scores buffer this model would need: `heads * MAX_SEQ * MAX_SEQ` floats.
    pub fn for_model(heads: u32, head_dim: u32) -> Self {
        let m = super::MAX_SEQ as u64;
        Self { heads, head_dim, scores_bytes: heads as u64 * m * m * 4 }
    }
}

/// The output tiles the compiled **attention** pipelines actually use.
///
/// Every QK/PV grid divides by these values. The linear layers do not: they divide
/// by the [`GemmTile`] they pick per dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmTiles {
    pub qk_bm: u32,
    pub qk_bn: u32,
    pub pv_bm: u32,
    pub pv_bn: u32,
}

impl GemmTiles {
    fn from_configs(qk: &LinearGemmConfig, pv: &LinearGemmConfig) -> Self {
        Self {
            qk_bm: qk.bm as u32,
            qk_bn: qk.bn as u32,
            pv_bm: pv.bm as u32,
            pv_bn: pv.bn as u32,
        }
    }

    /// The QK / PV dispatch extent for `seq` rows, `heads` heads.
    pub fn attn(&self, seq: u32, heads: u32, hd: u32) -> ((u32, u32, u32), (u32, u32, u32)) {
        (
            (seq.div_ceil(self.qk_bn), seq.div_ceil(self.qk_bm), heads),
            (hd.div_ceil(self.pv_bn), seq.div_ceil(self.pv_bm), heads),
        )
    }
}

/// The explicit bind group layout every linear GEMM pipeline shares.
///
/// One layout for all `(tile, epilogue)` pairs means one bind group per layer GEMM,
/// and the dispatch can switch between `128x64`, `64x64` and `64x64k16` — and between
/// epilogues — with no bind-group churn at all. With auto layouts, wgpu would hand
/// each pipeline its own layout object and every switch would need a duplicate bind
/// group.
fn linear_layout(gpu: &Gpu) -> wgpu::BindGroupLayout {
    let read = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("linear_gemm"),
        entries: &[
            read(0),
            read(1),
            read(2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
        ],
    })
}

/// The three 3-dispatch attention pipelines. Compiled only when the plan does not
/// select FlashAttention-2, or on demand from [`Kernels::ensure_fallback_attn`].
///
/// Keeping them behind an `Option` is not tidiness: each is a full WGSL module with
/// its own shared-tile staging, and compiling three pipelines that production never
/// dispatches is startup time and pipeline-cache noise on every launch.
pub struct FallbackAttnPipes {
    /// PV: the strided kernel at `head_dim` columns.
    pub gemm_n64: wgpu::ComputePipeline,
    /// QK^T: the strided kernel at `seq` columns.
    pub gemm_strided: wgpu::ComputePipeline,
    pub attn_sm: wgpu::ComputePipeline,
}

pub struct Pipes {
    /// `[tile.index()][epilogue.index()]`, `None` for the tiers this adapter cannot
    /// hold. Every entry shares [`Pipes::linear_layout`].
    gemm: [[Option<wgpu::ComputePipeline>; 4]; 3],
    /// The f32 `Plain` family, kept alive **only** when the main family is the f16
    /// variant: the classifier's `out_proj` stays strictly f32.
    gemm_f32_plain: [Option<wgpu::ComputePipeline>; 3],
    /// `true` when the linear family was compiled with the `SHADER_F16` staging
    /// variant (`NEMOTRON_F16_KERNEL=on` on an f16-capable adapter).
    pub use_f16: bool,
    /// Tiers that were compiled, widest first. `pick_linear_tile` only ever chooses
    /// from this list.
    pub linear_tiles: Vec<GemmTile>,
    /// The one explicit label every linear GEMM pipeline shares. Kept here rather
    /// than read back off a pipeline, so `bind_linear` works on an adapter that
    /// compiled only some of the tiers.
    pub linear_layout: wgpu::BindGroupLayout,
    pub ln: wgpu::ComputePipeline,
    pub rope_qk: wgpu::ComputePipeline,
    pub transpose: wgpu::ComputePipeline,
    pub col3: wgpu::ComputePipeline,
    pub tiles: GemmTiles,
    /// The subgroup width class the two row kernels were generated for.
    pub subgroup_mode: SubgroupMode,
    /// Rows one `attn_sm` workgroup covers for that mode.
    pub attn_sm_rows: u32,
    /// The 3-dispatch attention path, when it was compiled up front.
    fallback: Option<FallbackAttnPipes>,
    /// FlashAttention-2 (`cfg`, pipeline) when the plan selects it: **one** dispatch
    /// per layer, reading the packed `qkv` buffer and writing `ctx` in place.
    pub flash: Option<(FlashAttnCfg, wgpu::ComputePipeline)>,
    /// The decision [`select_flash_attn`] made, for `describe()` and the probes.
    pub plan: FlashAttnPlan,
}

impl Pipes {
    fn new(gpu: &Gpu, plan: FlashAttnPlan) -> Result<Self> {
        let max_wg = gpu.limits.max_compute_workgroup_storage_size;

        // ---- linear layers: the fused `vec4` family, f32 or the f16 staging variant
        let use_f16 = gpu.use_f16_kernel();
        let (linear_tiles, note) =
            select_linear_tiles_for(max_wg, gemm_tile_override(), use_f16);
        if let Some(note) = note {
            eprintln!("{note}");
        }
        let layout = linear_layout(gpu);
        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("linear_gemm"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let mut gemm: [[Option<wgpu::ComputePipeline>; 4]; 3] =
            [[None, None, None, None], [None, None, None, None], [None, None, None, None]];
        let mut gemm_f32_plain: [Option<wgpu::ComputePipeline>; 3] = [None, None, None];
        for tile in &linear_tiles {
            for ep in GemmEpilogue::ALL {
                let src = linear_gemm_wgsl(*tile, ep, use_f16);
                let pipe = gpu.pipeline_layout_no_zero(
                    &format!("gemm_{}_{}", tile.label(), ep.label()),
                    &src,
                    "gemm",
                    &pl,
                )?;
                gemm[tile.index()][ep.index()] = Some(pipe);
            }
            if use_f16 && tile.shared_bytes_for(false) <= max_wg {
                // `out_proj` is the one linear layer that stays f32: it produces the
                // logits the frame decoding thresholds, so it does not take a
                // precision reduction the rest of the tower can absorb. Only compile
                // f32 tiles that actually fit `max_wg` (on a 16 KiB f16 adapter, f16
                // unlocks 128x64/64x64 while f32 must stay on 64x64k16).
                let src = linear_gemm_wgsl(*tile, GemmEpilogue::Plain, false);
                gemm_f32_plain[tile.index()] = Some(gpu.pipeline_layout_no_zero(
                    &format!("gemm_{}_plain_f32", tile.label()),
                    &src,
                    "gemm",
                    &pl,
                )?);
            }
        }
        if use_f16 && gemm_f32_plain.iter().all(|p| p.is_none()) {
            let fallback = GemmTile::Tile64x64K16;
            let src = linear_gemm_wgsl(fallback, GemmEpilogue::Plain, false);
            gemm_f32_plain[fallback.index()] = Some(gpu.pipeline_layout_no_zero(
                &format!("gemm_{}_plain_f32", fallback.label()),
                &src,
                "gemm",
                &pl,
            )?);
        }

        // The attention tiles are a pure function of the storage limit and the
        // `GEMM_*` ablations, so they can be published even when the strided kernels
        // themselves are never compiled. They have to be computed with the *same*
        // flags `build_fallback` compiles with: `GEMM_DB` can shrink the chosen shape
        // to fit two buffers, and a grid that divides by the wrong shape computes
        // only part of every output tile.
        let bk_strided = std::env::var("GEMM_BK_STRIDED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let want_dbuf = std::env::var_os("GEMM_DB").is_some();
        let qk = select_strided_gemm_config(max_wg, 8, 8, bk_strided, want_dbuf);
        let pv = select_strided_gemm_config(max_wg, 8, 4, bk_strided, want_dbuf);
        let tiles = GemmTiles::from_configs(&qk, &pv);

        // ---- row kernels, generated for this adapter's subgroup width
        let mode = gpu.subgroup_mode();
        let ln = gpu.pipeline("ln", &ln_wgsl(mode), "ln")?;

        // ---- attention: one fused dispatch, or the three fallback pipelines
        let flash = if plan.use_flash {
            let cfg = flash_cfg_from_env(&plan);
            let src = flash_attn_wgsl(cfg);
            Some((cfg, gpu.pipeline_no_zero("flash_attn", &src, "flash_attn")?))
        } else {
            None
        };
        let fallback = if plan.use_flash {
            None
        } else {
            Some(Self::build_fallback(gpu, max_wg, mode, bk_strided)?)
        };

        Ok(Self {
            // The GEMM staging lane maps are asserted to write every shared slot
            // before the first read, so the spec-mandated zero-fill of workgroup
            // memory is dead work for these pipelines only.
            gemm,
            gemm_f32_plain,
            use_f16,
            linear_tiles,
            linear_layout: layout,
            ln,
            rope_qk: gpu.pipeline("rope_qk", ROPE_QK_WGSL, "rope_qk")?,
            transpose: gpu.pipeline("transpose_2d", TRANSPOSE_WGSL, "transpose_2d")?,
            col3: gpu.pipeline("col3", COL3_WGSL, "col3")?,
            tiles,
            subgroup_mode: mode,
            attn_sm_rows: attn_sm_rows_per_wg(mode),
            fallback,
            flash,
            plan,
        })
    }

    /// Compile the three 3-dispatch attention pipelines. Cheap enough to do lazily
    /// once, expensive enough not to do for a model that runs FlashAttention.
    fn build_fallback(
        gpu: &Gpu,
        max_wg: u32,
        mode: SubgroupMode,
        bk_strided: usize,
    ) -> Result<FallbackAttnPipes> {
        let want_dbuf = std::env::var_os("GEMM_DB").is_some();
        let qk = select_strided_gemm_config(max_wg, 8, 8, bk_strided, want_dbuf);
        let pv = select_strided_gemm_config(max_wg, 8, 4, bk_strided, want_dbuf);
        let qk_src = gemm_wgsl_cfg(&qk, true);
        if std::env::var_os("DUMP_STRIDED").is_some() {
            eprintln!("===== gemm_strided =====\n{qk_src}");
        }
        Ok(FallbackAttnPipes {
            gemm_n64: gpu.pipeline_no_zero("gemm_n64", &gemm_wgsl_cfg(&pv, true), "gemm")?,
            gemm_strided: gpu.pipeline_no_zero("gemm_strided", &qk_src, "gemm")?,
            attn_sm: gpu.pipeline("attn_sm", &attn_sm_wgsl(mode), "softmax_rows")?,
        })
    }

    /// The 3-dispatch pipelines, if they exist. Panics with a named message when a
    /// caller skipped [`Kernels::ensure_fallback_attn`].
    pub fn fallback_pipes(&self) -> &FallbackAttnPipes {
        self.fallback.as_ref().unwrap_or_else(|| {
            panic!("the 3-dispatch attention pipelines were not compiled; call ensure_fallback_attn first")
        })
    }

    /// FlashAttention-2, when this plan runs it.
    pub fn flash_attn(&self) -> Option<(FlashAttnCfg, &wgpu::ComputePipeline)> {
        self.flash.as_ref().map(|(cfg, pipe)| (*cfg, pipe))
    }

    /// The pipeline for one `(tile, epilogue)` pair. Panics only on a programming
    /// error: every tile the selector can return has been compiled.
    pub fn gemm_pipe(&self, tile: GemmTile, ep: GemmEpilogue) -> &wgpu::ComputePipeline {
        self.gemm[tile.index()][ep.index()]
            .as_ref()
            .unwrap_or_else(|| panic!("no {} GEMM pipeline was compiled", tile.label()))
    }

    /// The f32 `Plain` pipeline (and matching tile) for `out_proj`.
    ///
    /// Returns the tile that matches the compiled f32 pipeline so callers always
    /// dispatch the right `(BN, BM)` grid — even on a 16 KiB `SHADER_F16` adapter
    /// where the f16 family runs 128x64/64x64 but f32 must step down to `64x64k16`.
    pub fn gemm_plain_f32_pipe(&self, tile: GemmTile) -> (GemmTile, &wgpu::ComputePipeline) {
        if !self.use_f16 {
            return (tile, self.gemm_pipe(tile, GemmEpilogue::Plain));
        }
        if let Some(p) = self.gemm_f32_plain[tile.index()].as_ref() {
            return (tile, p);
        }
        for cand in GemmTile::ALL {
            if let Some(p) = self.gemm_f32_plain[cand.index()].as_ref() {
                return (cand, p);
            }
        }
        panic!("no f32 GEMM pipeline was compiled for out_proj")
    }
}

/// `NEMOTRON_FLASH_KV=single` swaps the 32 KiB separate `K`/`V` planes for one reused
/// 24 KiB plane. Both are correct; the separate one is the measured default because
/// it is the only one whose `K` read is conflict-free (see `flash_attn_wgsl`).
fn flash_cfg_from_env(plan: &FlashAttnPlan) -> FlashAttnCfg {
    let mut cfg = plan.cfg();
    if cfg.use_subgroup {
        match std::env::var("NEMOTRON_FLASH_KV").ok().as_deref() {
            Some("single") | Some("1") | Some("true") => cfg.split_kv = false,
            _ => {}
        }
    }
    // `NEMOTRON_FLASH_TILE=64x32|32x16` forces the tier, the way `NEMOTRON_GEMM_TILE`
    // forces a GEMM tier. The kernel is generated per (BQ, BK), so any tile is a valid
    // request as long as it fits the adapter's workgroup storage.
    if let Ok(v) = std::env::var("NEMOTRON_FLASH_TILE") {
        let mut forced = None;
        for (bq, bk) in [(64u32, 32u32), (64, 16), (32, 16), (32, 32)] {
            let cand = FlashAttnCfg {
                bq,
                bk,
                use_subgroup: cfg.use_subgroup,
                split_kv: cfg.split_kv,
            };
            if cand.shared_bytes() > plan.max_wg_storage {
                continue;
            }
            if v.trim() == format!("{bq}x{bk}") {
                forced = Some(cand);
            }
        }
        match forced {
            Some(c) => cfg = c,
            None => eprintln!("NEMOTRON_FLASH_TILE={v} is not 64x32|64x16|32x16|32x32; using the auto tier"),
        }
    }
    cfg
}

/// Scratch + pipelines + a ring of uniform buffers so several dispatches can
/// share one command encoder without stomping each other's uniforms.
pub struct Kernels {
    gpu: Gpu,
    pipes: Pipes,
    uniforms: Vec<wgpu::Buffer>,
    uni_used: usize,
    uniforms8: Vec<wgpu::Buffer>,
    uni_used8: usize,
    dummy_bias: wgpu::Buffer,
    /// Whether the `n <= 512` narrow-tile clause applies on this adapter.
    /// It is the six-SM crossover, so it is enabled only on discrete cards.
    narrow_small_n: std::cell::Cell<bool>,
}

impl Kernels {
    /// Device + pipelines for a caller that has no model in hand: the 3-dispatch
    /// attention path is compiled up front and no FlashAttention decision is made
    /// (an unknown `head_dim` keeps the plan on the fallback). Kernel tests and the
    /// probes use this; [`Self::new_with_device_attn`] is the production entry point.
    pub fn new_with_device(selector: &DeviceSelector) -> Result<Self> {
        Self::new_with_device_attn(selector, AttnShape { heads: 0, head_dim: 0, scores_bytes: 0 })
    }

    /// Device + pipelines for a model with this attention geometry.
    ///
    /// [`select_flash_attn`] runs here, once: when it selects FlashAttention-2 the
    /// three fallback pipelines are not compiled and a caller that wants them
    /// (`ATTN_GEMM_CHECK`, `SM_CHECK`, `ATTN_BENCH` under `NEMOTRON_FLASH_ATTN=off`)
    /// has to ask for them through [`Self::ensure_fallback_attn`].
    pub fn new_with_device_attn(selector: &DeviceSelector, shape: AttnShape) -> Result<Self> {
        let gpu = Gpu::new_with_selector(selector)?;
        let plan = select_flash_attn(
            gpu.limits.max_compute_workgroup_storage_size,
            gpu.has_subgroup_8(),
            shape.head_dim,
            shape.scores_bytes,
            gpu.effective_max_binding(),
            FlashAttnOverride::from_env(),
        );
        let pipes = Pipes::new(&gpu, plan)?;
        let dummy_bias = gpu.storage("dummy_bias", 2048 * 4);
        gpu.upload_f32(&dummy_bias, &[0.0f32; 2048]);
        // The `n <= 512` clause is the six-SM crossover measured on a discrete
        // P104-100; an integrated GPU's shared memory system prefers the wide
        // tile on the same shape (M4: 0.228 s against 0.243 s for the whole
        // forward). The padding clauses stay geometry-only, and
        // `NEMOTRON_GEMM_TILE` still overrides everything.
        let narrow_small_n = gpu.info.device_type == wgpu::DeviceType::DiscreteGpu;
        Ok(Self {
            gpu,
            pipes,
            uniforms: Vec::new(),
            uniforms8: Vec::new(),
            uni_used: 0,
            uni_used8: 0,
            dummy_bias,
            narrow_small_n: std::cell::Cell::new(narrow_small_n),
        })
    }

    /// Compile the 3-dispatch attention pipelines if they are not already there.
    ///
    /// Idempotent, and free on an adapter that compiled them at startup. Production
    /// inference under FlashAttention never calls it, which is the point: the three
    /// stages and the 32 MiB `scores` buffer they need are not created.
    pub fn ensure_fallback_attn(&mut self) -> Result<()> {
        if self.pipes.fallback.is_some() {
            return Ok(());
        }
        let fb = Pipes::build_fallback(
            &self.gpu,
            self.gpu.limits.max_compute_workgroup_storage_size,
            self.gpu.subgroup_mode(),
            std::env::var("GEMM_BK_STRIDED")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16),
        )?;
        self.pipes.fallback = Some(fb);
        Ok(())
    }

    /// The FlashAttention-2 pipeline and its variant, when the plan runs it.
    pub fn flash_attn(&self) -> Option<(FlashAttnCfg, &wgpu::ComputePipeline)> {
        self.pipes.flash_attn()
    }

    /// Whether this adapter runs the fused attention kernel.
    pub fn uses_flash_attn(&self) -> bool {
        self.pipes.flash.is_some()
    }

    /// The attention decision, for `describe()` and the probes.
    pub fn flash_plan(&self) -> &FlashAttnPlan {
        &self.pipes.plan
    }

    /// Whether the linear GEMM family is the `SHADER_F16` staging variant.
    pub fn use_f16_kernel(&self) -> bool {
        self.pipes.use_f16
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn dummy_bias(&self) -> &wgpu::Buffer {
        &self.dummy_bias
    }

    /// The attention tiles the compiled pipelines use; every QK/PV grid divides by
    /// these.
    pub fn tiles(&self) -> GemmTiles {
        self.pipes.tiles
    }

    /// The linear tiers this adapter can run, widest first.
    pub fn linear_tiles(&self) -> &[GemmTile] {
        &self.pipes.linear_tiles
    }

    /// The tile one `[m, n]` linear dispatch will use.
    pub fn linear_tile(&self, m: u32, n: u32) -> GemmTile {
        pick_linear_tile(m, n, &self.pipes.linear_tiles, self.narrow_small_n.get())
    }

    /// Replace the measured `n <= 512` clause with this adapter's own result.
    pub fn set_narrow_small_n(&self, value: bool) {
        self.narrow_small_n.set(value);
    }

    /// `(gx, gy)` of one linear dispatch: `ceil(n / BN)` by `ceil(m / BM)`.
    pub fn linear_grid(&self, m: u32, n: u32) -> (u32, u32) {
        let t = self.linear_tile(m, n);
        (n.div_ceil(t.bn()), m.div_ceil(t.bm()))
    }

    /// Record one fused linear GEMM: `C = ep(A @ W_T + bias)`.
    ///
    /// `bg` must have been built by [`Kernels::bind_linear`]; the tile and epilogue
    /// are chosen here, so the caller never has to know which instantiation runs.
    pub fn linear(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        m: u32,
        n: u32,
        ep: GemmEpilogue,
    ) {
        let tile = self.linear_tile(m, n);
        self.linear_with_tile(pass, bg, m, n, ep, tile);
    }

    /// [`Kernels::linear`] with the tier forced, for the tier-by-tier probes and
    /// tests. The bind group is the same object either way: every tier shares one
    /// explicit bind group layout.
    pub fn linear_with_tile(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        m: u32,
        n: u32,
        ep: GemmEpilogue,
        tile: GemmTile,
    ) {
        pass.set_pipeline(self.pipes.gemm_pipe(tile, ep));
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(tile.bn()), m.div_ceil(tile.bm()), 1);
    }

    /// `C = A @ W_T + bias` with the **f32** family, whatever the main family is.
    ///
    /// The classifier's `out_proj` runs here: it produces the logits the frame
    /// decoding thresholds against, so it does not take the f16 precision reduction
    /// the rest of the tower can absorb under `NEMOTRON_F16_KERNEL=on`. With f16 off
    /// this is the same pipeline as [`Self::linear`] with `Plain`, so it costs
    /// nothing.
    pub fn linear_f32_plain(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        m: u32,
        n: u32,
    ) {
        let wanted = self.linear_tile(m, n);
        let (tile, pipe) = self.pipes.gemm_plain_f32_pipe(wanted);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(tile.bn()), m.div_ceil(tile.bm()), 1);
    }

    /// The subgroup width class the `ln` / `attn_sm` pipelines were generated for.
    pub fn subgroup_mode(&self) -> SubgroupMode {
        self.pipes.subgroup_mode
    }

    pub fn make_uniform(&self, label: &str) -> wgpu::Buffer {
        self.gpu.uniform(label)
    }

    /// 32 bytes, for the RoPE uniform (and any other 8-word struct).
    pub fn make_uniform32(&self, label: &str) -> wgpu::Buffer {
        self.gpu.uniform_sized(label, 32)
    }

    /// 64-byte uniform, wide enough for [`StridedGemm`]'s shader struct.
    pub fn make_uniform64(&self, label: &str) -> wgpu::Buffer {
        self.gpu.uniform_sized(label, 64)
    }

    pub fn describe(&self) -> String {
        format!(
            "{} | {} | linear gemm {}",
            self.gpu.describe(),
            self.attn_desc(),
            if self.pipes.use_f16 { "f16 staging" } else { "f32" }
        )
    }

    /// Which attention path this device runs, and whether the 32 MiB `scores` buffer
    /// and the three fallback pipelines were skipped.
    pub fn attn_desc(&self) -> String {
        match &self.pipes.flash {
            Some((cfg, _)) => format!(
                "flash_attn BQ={} BK={} subgroup={} kv={} (1 dispatch/layer, 32 MiB \
                 scores buffer skipped, 3 fallback pipelines not compiled)",
                cfg.bq,
                cfg.bk,
                cfg.use_subgroup,
                if cfg.single_kv() { "single" } else { "split" }
            ),
            None => self.pipes.plan.describe(),
        }
    }

    pub fn storage(&self, label: &str, n_f32: usize) -> wgpu::Buffer {
        self.gpu.storage(label, (n_f32 * 4) as u64)
    }

    /// Upload raw bytes into a fresh storage buffer — the zero-copy weight path.
    pub fn upload_bytes_new(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        let b = self.gpu.storage(label, bytes.len() as u64);
        self.gpu.upload(&b, bytes);
        b
    }

    pub fn upload_new(&self, label: &str, data: &[f32]) -> wgpu::Buffer {
        self.upload_bytes_new(label, bytemuck::cast_slice(data))
    }

    pub fn begin(&mut self) {
        self.uni_used = 0;
        self.uni_used8 = 0;
    }

    /// 32-byte uniform from the per-encoder ring.
    pub fn uniform8(&mut self, v: [u32; 8]) -> wgpu::Buffer {
        if self.uni_used8 >= self.uniforms8.len() {
            let n = self.uniforms8.len();
            self.uniforms8.push(self.gpu.uniform_sized(&format!("u8_{n}"), 32));
        }
        self.gpu.queue.write_buffer(&self.uniforms8[self.uni_used8], 0, bytemuck::cast_slice(&v));
        let b = self.uniforms8[self.uni_used8].clone();
        self.uni_used8 += 1;
        b
    }

    fn uniform(&mut self, u: U4) -> wgpu::Buffer {
        if self.uni_used >= self.uniforms.len() {
            let n = self.uniforms.len();
            self.uniforms.push(self.gpu.uniform(&format!("u{n}")));
        }
        self.gpu
            .queue
            .write_buffer(&self.uniforms[self.uni_used], 0, bytemuck::bytes_of(&u));
        let i = self.uni_used;
        self.uni_used += 1;
        self.uniforms[i].clone()
    }

    pub fn pipes(&self) -> &Pipes {
        &self.pipes
    }

    pub fn write_uniform(&self, buf: &wgpu::Buffer, a: u32, b: u32, c: u32, d: u32) {
        self.gpu
            .queue
            .write_buffer(buf, 0, bytemuck::bytes_of(&U4 { a, b, c, d }));
    }

    /// Eight-word uniform, for the single-dispatch Q+K RoPE (`seq, heads, hd,
    /// hidden, row_stride`).
    pub fn write_uniform8(&self, buf: &wgpu::Buffer, v: [u32; 8]) {
        self.gpu.queue.write_buffer(buf, 0, bytemuck::cast_slice(&v));
    }

    /// Rewrite a 48-byte strided-GEMM uniform. Safe to call once per submit: the
    /// attention shapes are the same for every layer, so one buffer each is enough
    /// and never aliased inside a command encoder.
    pub fn write_uniform_g16(&self, buf: &wgpu::Buffer, p: &StridedGemm) {
        self.gpu.queue.write_buffer(
            buf,
            0,
            bytemuck::bytes_of(&G16 {
                m: p.m,
                n: p.n,
                k: p.k,
                a_rs: p.a_rs,
                a_base: p.a_base,
                a_cs: p.a_cs,
                a_zs: p.a_zs,
                w_rs: p.w_rs,
                w_base: p.w_base,
                w_cs: p.w_cs,
                w_zs: p.w_zs,
                c_rs: p.c_rs,
                c_base: p.c_base,
                c_zs: p.c_zs,
                flags: 0,
                _pad: 0,
            }),
        );
    }

    pub fn bind5(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::Buffer,
        b1: &wgpu::Buffer,
        b2: &wgpu::Buffer,
        b3: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = pipe.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b3.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: uni.as_entire_binding() },
            ],
        })
    }

    /// The five-binding bind group of the linear GEMM family, built against the one
    /// explicit layout all of its pipelines share — so this single bind group drives
    /// every tile and every epilogue.
    pub fn bind_linear(
        &self,
        b0: &wgpu::Buffer,
        b1: &wgpu::Buffer,
        b2: &wgpu::Buffer,
        b3: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = &self.pipes.linear_layout;
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("linear_gemm"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b3.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: uni.as_entire_binding() },
            ],
        })
    }

    pub fn bind4(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::Buffer,
        b1: &wgpu::Buffer,
        b2: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = pipe.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: uni.as_entire_binding() },
            ],
        })
    }

    pub fn bind3(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::Buffer,
        b1: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = pipe.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: uni.as_entire_binding() },
            ],
        })
    }

    pub fn bind2(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = pipe.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: uni.as_entire_binding() },
            ],
        })
    }

    /// One LayerNorm row per workgroup. `cols` selects nothing here — the shader
    /// takes its `cols == 512` fast path from the uniform — but the dispatch count is
    /// `rows`, one workgroup each, so it is passed explicitly for clarity.
    pub fn ln_rows(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, rows: u32) {
        pass.set_pipeline(&self.pipes.ln);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(rows, 1, 1);
    }

    /// In-place scaled softmax over the `valid` leading columns of each
    /// `[rows, cols]` row. Columns `valid..cols` are zeroed, which is how the
    /// attention mask keeps padded keys out of the PV product.
    pub fn attn_softmax(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        s: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        valid: u32,
        scale: f32,
    ) {
        self.ensure_fallback_attn().expect("3-dispatch attention pipelines");
        let pipe = self.pipes.fallback_pipes().attn_sm.clone();
        let uni = self.uniform(U4 { a: rows, b: cols, c: valid, d: scale.to_bits() });
        let bg = self.bind2(&pipe, s, &uni);
        let per_wg = self.pipes.attn_sm_rows;
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(rows.div_ceil(per_wg), 1, 1);
    }

    /// Grid of one `attn_sm` dispatch at `rows` rows.
    pub fn attn_softmax_grid(&self, rows: u32) -> u32 {
        rows.div_ceil(self.pipes.attn_sm_rows)
    }

    /// Grid of one `rope_qk` dispatch: one thread per `(row, head, pair)`.
    pub fn rope_qk_grid(seq: u32, heads: u32, hd: u32) -> u32 {
        (seq * heads * (hd / 2)).div_ceil(64)
    }

    /// GPU-side `[n, k] -> [k, n_pad]` transpose into `dst`, with the columns
    /// `n..n_pad` zero-filled.
    ///
    /// Used once per linear weight at load time and by the probes that build their
    /// own weight matrices.
    pub fn transpose_2d(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        n: u32,
        k: u32,
    ) {
        let npad = (n + 3) & !3;
        let uni = self.uniform(U4 { a: n, b: k, c: npad, d: 0 });
        let bg = self.bind3(&self.pipes.transpose, src, dst, &uni);
        pass.set_pipeline(&self.pipes.transpose);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(k.div_ceil(16), npad.div_ceil(16), 1);
    }

    /// Single-dispatch Q+K RoPE over a packed `[seq, 3*hidden]` buffer.
    ///
    /// The encoder uses the prebuilt `shared_bg.rope_qk` bind group instead; this
    /// stays for the probes that own their own buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_qk(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        cos: &wgpu::Buffer,
        sin: &wgpu::Buffer,
        seq: u32,
        heads: u32,
        hd: u32,
        hidden: u32,
        row_stride: u32,
    ) {
        let uni = self.uniform8([seq, heads, hd, hidden, row_stride, 0, 0, 0]);
        let bg = self.bind4(&self.pipes.rope_qk, x, cos, sin, &uni);
        pass.set_pipeline(&self.pipes.rope_qk);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(Self::rope_qk_grid(seq, heads, hd), 1, 1);
    }

    pub fn submit(&self, enc: wgpu::CommandEncoder) {
        self.gpu.queue.submit([enc.finish()]);
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.gpu.device.create_command_encoder(&Default::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published attention tiles must be the ones the selected config describes,
    /// otherwise a grid and its pipeline disagree.
    #[test]
    fn attention_tiles_track_the_selected_configs() {
        let qk = select_strided_gemm_config(49_152, 8, 8, 16, false);
        let pv = select_strided_gemm_config(49_152, 8, 4, 16, false);
        let t = GemmTiles::from_configs(&qk, &pv);
        assert_eq!((t.qk_bm, t.qk_bn), (128, 128));
        assert_eq!((t.pv_bm, t.pv_bn), (128, 64));
        // 380 rows, 8 heads: 3 row tiles of 128, one column tile of 128 for QK, one
        // column tile of 64 for PV.
        let (qk_g, pv_g) = t.attn(380, 8, 64);
        assert_eq!(qk_g, (3, 3, 8));
        assert_eq!(pv_g, (1, 3, 8));
    }

    /// On an adapter under the 16,896 B the tuned attention tile needs (the WebGPU
    /// floor is 16,384 B) every grid shrinks with the tile instead of overflowing.
    #[test]
    fn attention_tiles_shrink_on_a_min_spec_adapter() {
        let qk = select_strided_gemm_config(16_000, 8, 8, 16, false);
        let pv = select_strided_gemm_config(16_000, 8, 4, 16, false);
        let t = GemmTiles::from_configs(&qk, &pv);
        assert_eq!((t.qk_bm, t.qk_bn), (64, 64));
        assert_eq!((t.pv_bm, t.pv_bn), (128, 64));
        let (qk_g, pv_g) = t.attn(130, 8, 64);
        assert_eq!(qk_g, (130u32.div_ceil(64), 130u32.div_ceil(64), 8));
        assert_eq!(pv_g, (1, 130u32.div_ceil(128), 8));
    }

    /// The `rope_qk` grid is one thread per `(row, head, pair)`.
    #[test]
    fn rope_qk_grid_covers_every_pair() {
        // 380 rows, 8 heads, 32 pairs per head = 97,280 threads / 64 = 1,520.
        assert_eq!(Kernels::rope_qk_grid(380, 8, 64), 380 * 8 * 32 / 64);
        assert_eq!(Kernels::rope_qk_grid(4, 8, 64), 4 * 8 * 32 / 64);
    }
}

/// Kernel-level GPU tests: one device, one lock, no checkpoint needed.
///
/// Everything here compares a kernel against a CPU reference it can build itself, so
/// these run on any machine with a Vulkan/Metal/DX12 adapter. The checks that need
/// the real weights live in `bench.rs` and `gpu_check`.
#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::gpu::testutil;

    fn new_kernels() -> Kernels {
        Kernels::new_with_device(&testutil::test_selector()).expect("device")
    }

    fn val(i: usize) -> f32 {
        ((i as f32 * 0.017).sin()) * 0.5 + ((i as f32 * 0.0031).cos())
    }

    /// Same `erf` approximation the generated `Gelu` epilogue carries.
    fn erf_as(z: f32) -> f32 {
        let ax = z.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t
                * (-ax * ax).exp();
        if z >= 0.0 {
            y
        } else {
            -y
        }
    }

    fn epi(ep: GemmEpilogue, acc: f32, residual: f32) -> f32 {
        match ep {
            GemmEpilogue::Plain => acc,
            GemmEpilogue::Relu => acc.max(0.0),
            GemmEpilogue::Gelu => 0.5 * acc * (1.0 + erf_as(acc * std::f32::consts::FRAC_1_SQRT_2)),
            GemmEpilogue::ResidualAdd => residual + acc,
        }
    }

    /// `[N, K] -> [K, N_pad]` on the GPU against the same transpose on the CPU, with
    /// the zero padding of columns `N..N_pad` checked explicitly (the destination is
    /// pre-filled with a sentinel, so a slot the kernel forgot to write cannot pass
    /// as a zero).
    #[test]
    fn transpose_2d_matches_cpu_including_padding() {
        let _g = testutil::lock();
        let mut k = new_kernels();
        for (n, kk) in [(8u32, 192u32), (13, 7), (24, 512), (100, 3), (192, 576), (512, 512)] {
            let npad = (n + 3) & !3;
            let src: Vec<f32> = (0..(n as usize * kk as usize)).map(val).collect();
            let s = k.upload_new("t_src", &src);
            let total = kk as usize * npad as usize;
            let d = k.storage("t_dst", total);
            k.gpu().upload_f32(&d, &vec![-7.0f32; total]);
            let mut enc = k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                k.transpose_2d(&mut pass, &s, &d, n, kk);
            }
            k.submit(enc);
            let got = k.gpu().readback_f32(&d, total).expect("transpose readback");
            let mut worst = 0.0f64;
            for r in 0..kk as usize {
                for c in 0..npad as usize {
                    let want = if c < n as usize { src[c * kk as usize + r] } else { 0.0 };
                    worst = worst.max((got[r * npad as usize + c] - want).abs() as f64);
                }
            }
            assert_eq!(worst, 0.0, "n={n} k={kk} npad={npad}: maxdiff {worst}");
        }
    }

    /// LayerNorm against a CPU reference, for every subgroup mode this device can
    /// actually execute: `Warp32` only where the subgroups really are 32 wide,
    /// `Generic` everywhere (it reads `subgroup_size`), `None` nowhere special.
    ///
    /// `cols = 512` is the register-resident fast path, the others are the strided
    /// fallback, and one row is all zeros — a silent frame, where a rounding-negative
    /// variance used to turn the whole row into NaN.
    #[test]
    fn layer_norm_matches_cpu_for_every_executable_mode() {
        let _g = testutil::lock();
        let k = new_kernels();
        let device = k.subgroup_mode();
        for mode in [SubgroupMode::Warp32, SubgroupMode::Generic, SubgroupMode::None] {
            if mode == SubgroupMode::Warp32 && device != SubgroupMode::Warp32 {
                continue;
            }
            let pipe = k.gpu().pipeline("ln_test", &ln_wgsl(mode), "ln").expect("ln pipeline");
            for cols in [512u32, 192, 100] {
                let rows = 5u32;
                let mut x: Vec<f32> = (0..(rows as usize * cols as usize))
                    .map(|i| val(i + 3) * 2.0)
                    .collect();
                // row 1 is silent: constant, so var == 0 exactly.
                for c in 0..cols as usize {
                    x[cols as usize + c] = 0.25;
                }
                // row 2 is all zeros.
                for c in 0..cols as usize {
                    x[2 * cols as usize + c] = 0.0;
                }
                let wt: Vec<f32> = (0..cols as usize).map(|i| 1.0 + val(i + 11) * 0.1).collect();
                let bs: Vec<f32> = (0..cols as usize).map(|i| val(i + 17) * 0.2).collect();
                let eps = 1e-5f32;
                let xb = k.upload_new("ln_x", &x);
                let wb = k.upload_new("ln_w", &wt);
                let bb = k.upload_new("ln_b", &bs);
                let yb = k.storage("ln_y", rows as usize * cols as usize);
                let uni = k.make_uniform("ln_u");
                k.write_uniform(&uni, cols, eps.to_bits(), 0, 0);
                let bg = k.bind5(&pipe, &xb, &wb, &bb, &yb, &uni);
                let mut enc = k.encoder();
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(rows, 1, 1);
                }
                k.submit(enc);
                let got = k
                    .gpu()
                    .readback_f32(&yb, rows as usize * cols as usize)
                    .expect("ln readback");
                let mut worst = 0.0f64;
                for r in 0..rows as usize {
                    let base = r * cols as usize;
                    let mean = x[base..base + cols as usize].iter().sum::<f32>() / cols as f32;
                    let var = x[base..base + cols as usize]
                        .iter()
                        .map(|v| (v - mean) * (v - mean))
                        .sum::<f32>()
                        / cols as f32;
                    let inv = 1.0 / (var.max(0.0) + eps).sqrt();
                    for c in 0..cols as usize {
                        let want = (x[base + c] - mean) * inv * wt[c] + bs[c];
                        let d = (got[base + c] - want).abs() as f64;
                        assert!(
                            got[base + c].is_finite(),
                            "{mode:?} cols={cols} row={r}: non-finite output"
                        );
                        worst = worst.max(d);
                    }
                }
                assert!(
                    worst < 1e-3,
                    "{mode:?} cols={cols}: maxdiff {worst} (silent row must not NaN)"
                );
            }
        }
    }

    /// The softmax against a CPU reference for every executable subgroup mode, over
    /// `valid == cols`, `valid < cols` (the masked tail must come back exactly zero)
    /// and `valid == 0` (no NaN).
    #[test]
    fn attn_softmax_matches_cpu_for_every_executable_mode() {
        let _g = testutil::lock();
        let k = new_kernels();
        let device = k.subgroup_mode();
        for mode in [SubgroupMode::Warp32, SubgroupMode::Generic, SubgroupMode::None] {
            if mode == SubgroupMode::Warp32 && device != SubgroupMode::Warp32 {
                continue;
            }
            let pipe = k
                .gpu()
                .pipeline("sm_test", &attn_sm_wgsl(mode), "softmax_rows")
                .expect("attn_sm pipeline");
            let per_wg = attn_sm_rows_per_wg(mode);
            let scale = 1.0f32 / 8.0;
            for (cols, valid) in [(512u32, 512u32), (512, 300), (380, 380), (380, 0)] {
                let rows = per_wg * 2 + 1;
                let data: Vec<f32> = (0..(rows as usize * cols as usize))
                    .map(|i| (i as f32 * 0.021).sin() * 3.0)
                    .collect();
                let s = k.upload_new("sm_s", &data);
                let uni = k.make_uniform("sm_u");
                k.write_uniform(&uni, rows, cols, valid, scale.to_bits());
                let bg = k.bind2(&pipe, &s, &uni);
                let mut enc = k.encoder();
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(rows.div_ceil(per_wg), 1, 1);
                }
                k.submit(enc);
                let got = k
                    .gpu()
                    .readback_f32(&s, rows as usize * cols as usize)
                    .expect("softmax readback");
                let mut worst = 0.0f64;
                for r in 0..rows as usize {
                    let base = r * cols as usize;
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..valid as usize {
                        mx = mx.max(data[base + j]);
                    }
                    let mut sum = 0.0f32;
                    for j in 0..valid as usize {
                        sum += ((data[base + j] - mx) * scale).exp();
                    }
                    for j in 0..cols as usize {
                        let want = if j < valid as usize && sum > 0.0 {
                            ((data[base + j] - mx) * scale).exp() / sum
                        } else {
                            0.0
                        };
                        assert!(got[base + j].is_finite(), "{mode:?}: non-finite at {r},{j}");
                        worst = worst.max((got[base + j] - want).abs() as f64);
                    }
                }
                assert!(
                    worst < 1e-5,
                    "{mode:?} rows={rows} cols={cols} valid={valid}: maxdiff {worst}"
                );
            }
        }
    }

    /// Every compiled tile tier x every epilogue, against a CPU reference, on the
    /// shapes the model launches plus the narrow ones (`n = 8`, `n = 24`, `k = 192`).
    #[test]
    fn every_linear_tile_and_epilogue_matches_cpu() {
        let _g = testutil::lock();
        let mut k = new_kernels();
        let tiles = k.linear_tiles().to_vec();
        assert!(!tiles.is_empty());
        let shapes: [(u32, u32, u32); 8] = [
            (128, 128, 512),
            (380, 512, 512),
            (380, 2048, 512),
            (505, 512, 512),
            (684, 512, 512),
            (380, 192, 512),
            (380, 8, 192),
            (17, 24, 512),
        ];
        for (m, n, kk) in shapes {
            let (mi, ni, ki) = (m as usize, n as usize, kk as usize);
            let a: Vec<f32> = (0..mi * ki).map(val).collect();
            let wrow: Vec<f32> = (0..ni * ki).map(|i| val(i + 7)).collect();
            let bias: Vec<f32> = (0..ni).map(|i| val(i + 13) * 0.1).collect();
            let res: Vec<f32> = (0..mi * ni).map(|i| val(i + 29) * 0.5).collect();
            // One CPU pass, four epilogues: the accumulator dominates, so the
            // references are effectively free next to the 96 GPU dispatches below.
            let mut want = vec![vec![0f32; mi * ni]; GemmEpilogue::ALL.len()];
            for i in 0..mi {
                for j in 0..ni {
                    let mut acc = 0.0f32;
                    for t in 0..ki {
                        acc += a[i * ki + t] * wrow[j * ki + t];
                    }
                    acc += bias[j];
                    for ep in GemmEpilogue::ALL {
                        want[ep.index()][i * ni + j] = epi(ep, acc, res[i * ni + j]);
                    }
                }
            }
            let ab = k.upload_new("gt_a", &a);
            let ws = k.upload_new("gt_w", &wrow);
            let npad = (n + 3) & !3;
            let wd = k.storage("gt_wt", ki * npad as usize);
            let bb = k.upload_new("gt_b", &bias);
            let cb = k.storage("gt_c", mi * ni);
            let mut enc = k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                k.transpose_2d(&mut pass, &ws, &wd, n, kk);
            }
            k.submit(enc);
            let uni = k.make_uniform("gt_u");
            k.write_uniform(&uni, m, n, kk, 1);
            let bg = k.bind_linear(&ab, &wd, &bb, &cb, &uni);
            for tile in &tiles {
                for ep in GemmEpilogue::ALL {
                    // `ResidualAdd` reads its own output, so the buffer has to hold
                    // the residual before every run.
                    if ep == GemmEpilogue::ResidualAdd {
                        k.gpu().upload_f32(&cb, &res);
                    }
                    let mut enc = k.encoder();
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        k.linear_with_tile(&mut pass, &bg, m, n, ep, *tile);
                    }
                    k.submit(enc);
                    let got = k.gpu().readback_f32(&cb, mi * ni).expect("gemm readback");
                    let mut worst = 0.0f64;
                    for (g, w) in got.iter().zip(&want[ep.index()]) {
                        worst = worst.max((*g - *w).abs() as f64);
                    }
                    assert!(
                        worst < 1e-3,
                        "{} / {} at {m}x{n}x{kk}: maxdiff {worst}",
                        tile.label(),
                        ep.label()
                    );
                }
            }
        }
    }

    /// The single-dispatch Q+K RoPE: Q rotated, K rotated with the same table entry,
    /// V byte-identical.
    #[test]
    fn rope_qk_rotates_q_and_k_only() {
        let _g = testutil::lock();
        let mut k = new_kernels();
        let (seq, nh, hd) = (17u32, 8u32, 64u32);
        let hidden = nh * hd;
        let rs = 3 * hidden;
        let half = hd / 2;
        let cos: Vec<f32> = (0..(seq * hd) as usize)
            .map(|i| {
                let (t, c) = (i as u32 / hd, i as u32 % hd);
                (t as f32 * (c % half) as f32 * 0.01).cos()
            })
            .collect();
        let sin: Vec<f32> = (0..(seq * hd) as usize)
            .map(|i| {
                let (t, c) = (i as u32 / hd, i as u32 % hd);
                (t as f32 * (c % half) as f32 * 0.01).sin()
            })
            .collect();
        let data: Vec<f32> = (0..(seq * rs) as usize)
            .map(|i| {
                let blk = (i as u32 % rs) / hidden;
                (i as f32 * 0.013).sin() + blk as f32 * 0.5
            })
            .collect();
        let xb = k.upload_new("rq_x", &data);
        let cb = k.upload_new("rq_c", &cos);
        let sb = k.upload_new("rq_s", &sin);
        k.begin();
        let mut enc = k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            k.rope_qk(&mut pass, &xb, &cb, &sb, seq, nh, hd, hidden, rs);
        }
        k.submit(enc);
        let got = k.gpu().readback_f32(&xb, (seq * rs) as usize).expect("rope readback");
        let mut worst_qk = 0.0f64;
        let mut worst_v = 0.0f64;
        for t in 0..seq as usize {
            for head in 0..nh as usize {
                let row = t * rs as usize + head * hd as usize;
                let c = t * hd as usize;
                for blk in [0usize, hidden as usize] {
                    for i in 0..half as usize {
                        let b = row + blk + i;
                        let x1 = data[b];
                        let x2 = data[b + half as usize];
                        let w0 = x1 * cos[c + i] - x2 * sin[c + i];
                        let w1 = x2 * cos[c + half as usize + i] + x1 * sin[c + half as usize + i];
                        worst_qk = worst_qk
                            .max((got[b] - w0).abs() as f64)
                            .max((got[b + half as usize] - w1).abs() as f64);
                    }
                }
                for i in 0..hd as usize {
                    let b = row + 2 * hidden as usize + i;
                    worst_v = worst_v.max((got[b] - data[b]).abs() as f64);
                }
            }
        }
        assert!(worst_qk < 1e-5, "Q/K maxdiff {worst_qk}");
        assert_eq!(worst_v, 0.0, "the V block must be untouched, maxdiff {worst_v}");
    }
}
