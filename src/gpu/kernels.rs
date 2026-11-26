//! Compute-kernel dispatch: pipelines, bind groups, uniform ring.
//!
//! [`Kernels`] owns the device and every pipeline, and hands out bind groups plus
//! uniform slots from a per-encoder ring so several dispatches can share one command
//! buffer without stomping each other's uniforms.
//!
//! The GEMM tile shapes are **not** compile-time constants here: `Pipes::new` asks
//! [`super::gemm_wgsl::select_linear_gemm_config`] / `select_strided_gemm_config` for
//! the largest tile the adapter's workgroup-storage limit can hold, and publishes the
//! result as [`GemmTiles`]. Every dispatch grid in this crate reads its row/column
//! tile from there, because a grid that disagrees with the instantiation it runs
//! computes only part of every output tile and still returns plausible numbers.

use super::device::{DeviceSelector, Gpu};
use super::gemm_wgsl::{
    gemm_wgsl_cfg, select_linear_gemm_config, select_strided_gemm_config, LinearGemmConfig,
};
use crate::error::Result;

const LN_WGSL: &str = include_str!("shaders/ln.wgsl");
const UNARY_WGSL: &str = include_str!("shaders/unary.wgsl");
const ADD_WGSL: &str = include_str!("shaders/add.wgsl");
const ROPE_WGSL: &str = include_str!("shaders/rope.wgsl");
const ATTN_SM_WGSL: &str = include_str!("shaders/attn_sm.wgsl");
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

/// The output tiles the compiled pipelines actually use.
///
/// Every grid divides by these values, never by the `GEMM_BM` / `GEMM_BN` constants:
/// the constants describe the tuned default, while a 16 KiB adapter gets a different
/// instantiation of the same kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmTiles {
    pub linear_bm: u32,
    pub linear_bn: u32,
    pub qk_bm: u32,
    pub qk_bn: u32,
    pub pv_bm: u32,
    pub pv_bn: u32,
}

impl GemmTiles {
    fn from_configs(lin: &LinearGemmConfig, qk: &LinearGemmConfig, pv: &LinearGemmConfig) -> Self {
        Self {
            linear_bm: lin.bm as u32,
            linear_bn: lin.bn as u32,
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

pub struct Pipes {
    pub gemm: wgpu::ComputePipeline,
    /// The 64-row-row-tile instantiation, see `gemm_wave_bm`. Compiled only when
    /// `GEMM_WAVETILE` asks for it *and* the adapter can hold its shared tile.
    pub gemm_m64: Option<wgpu::ComputePipeline>,
    /// PV: the strided kernel at `head_dim` columns.
    pub gemm_n64: wgpu::ComputePipeline,
    /// QK^T: the strided kernel at `seq` columns.
    pub gemm_strided: wgpu::ComputePipeline,
    pub ln: wgpu::ComputePipeline,
    pub unary: wgpu::ComputePipeline,
    pub add: wgpu::ComputePipeline,
    pub rope: wgpu::ComputePipeline,
    pub attn_sm: wgpu::ComputePipeline,
    pub col3: wgpu::ComputePipeline,
    pub tiles: GemmTiles,
}

impl Pipes {
    fn new(gpu: &Gpu) -> Result<Self> {
        let max_wg = gpu.limits.max_compute_workgroup_storage_size;
        let want_bm64 = std::env::var("GEMM_BM").ok().as_deref() == Some("64");
        let want_bk = std::env::var("GEMM_BK").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let bk_strided = std::env::var("GEMM_BK_STRIDED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let want_dbuf = std::env::var_os("GEMM_DB").is_some();
        let want_padcoal = std::env::var_os("GEMM_NOPADCOAL").is_none();

        // Linear layers. `GEMM_BM=64` re-tiles the shared pipeline itself; otherwise
        // the tuned 128-row tile is kept and the 64-row one becomes a second
        // pipeline `gemm_wave_bm` can pick per dispatch.
        let lin = select_linear_gemm_config(max_wg, want_bm64, want_bk, want_dbuf, want_padcoal);
        let lin_src = gemm_wgsl_cfg(&lin, false);
        let wide = select_linear_gemm_config(max_wg, true, want_bk, want_dbuf, want_padcoal);
        let want_m64 = std::env::var_os("GEMM_WAVETILE").is_some()
            && !want_bm64
            && wide.shared_bytes() <= max_wg as usize;
        let gemm_m64 = if want_m64 {
            let src = gemm_wgsl_cfg(&wide, false);
            Some(gpu.pipeline_no_zero("gemm_m64", &src, "gemm")?)
        } else {
            None
        };

        // Attention. QK is 128x128 and PV 128x64 on a desktop adapter; both shrink on
        // a 16 KiB one. `dbuf` is dropped before any tile shape is.
        let qk = select_strided_gemm_config(max_wg, 8, 8, bk_strided, want_dbuf);
        let pv = select_strided_gemm_config(max_wg, 8, 4, bk_strided, want_dbuf);
        let qk_src = gemm_wgsl_cfg(&qk, true);
        if std::env::var_os("DUMP_STRIDED").is_some() {
            eprintln!("===== gemm_strided =====\n{qk_src}");
        }
        let tiles = GemmTiles::from_configs(&lin, &qk, &pv);

        Ok(Self {
            // The GEMM staging lane map is asserted to tile the whole shared tile and
            // writes it before the first read, so the spec-mandated zero-fill of
            // workgroup memory is dead work for these four pipelines only.
            gemm: gpu.pipeline_no_zero("gemm", &lin_src, "gemm")?,
            gemm_m64,
            gemm_n64: gpu.pipeline_no_zero("gemm_n64", &gemm_wgsl_cfg(&pv, true), "gemm")?,
            gemm_strided: gpu.pipeline_no_zero("gemm_strided", &qk_src, "gemm")?,
            ln: gpu.pipeline("ln", LN_WGSL, "ln")?,
            unary: gpu.pipeline("unary", UNARY_WGSL, "unary")?,
            add: gpu.pipeline("add", ADD_WGSL, "add")?,
            rope: gpu.pipeline("rope", ROPE_WGSL, "rope")?,
            attn_sm: gpu.pipeline("attn_sm", ATTN_SM_WGSL, "softmax_rows")?,
            col3: gpu.pipeline("col3", COL3_WGSL, "col3")?,
            tiles,
        })
    }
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
}

impl Kernels {
    pub fn new_with_device(selector: &DeviceSelector) -> Result<Self> {
        let gpu = Gpu::new_with_selector(selector)?;
        let pipes = Pipes::new(&gpu)?;
        let dummy_bias = gpu.storage("dummy_bias", 2048 * 4);
        gpu.upload_f32(&dummy_bias, &[0.0f32; 2048]);
        Ok(Self {
            gpu,
            pipes,
            uniforms: Vec::new(),
            uniforms8: Vec::new(),
            uni_used: 0,
            uni_used8: 0,
            dummy_bias,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn dummy_bias(&self) -> &wgpu::Buffer {
        &self.dummy_bias
    }

    /// The tiles the compiled pipelines use; every grid divides by these.
    pub fn tiles(&self) -> GemmTiles {
        self.pipes.tiles
    }

    pub fn make_uniform(&self, label: &str) -> wgpu::Buffer {
        self.gpu.uniform(label)
    }

    /// 32 bytes, for the RoPE uniform.
    pub fn make_uniform32(&self, label: &str) -> wgpu::Buffer {
        self.gpu.uniform_sized(label, 32)
    }

    /// 64-byte uniform, wide enough for [`StridedGemm`]'s shader struct.
    pub fn make_uniform64(&self, label: &str) -> wgpu::Buffer {
        self.gpu.uniform_sized(label, 64)
    }

    pub fn describe(&self) -> String {
        self.gpu.describe()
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

    /// 32-byte uniform, for the RoPE kernel's column offset + row stride.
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

    /// RoPE's uniform: sequence, heads, head_dim, the column block being rotated
    /// and the packed buffer's row stride. Five values, so it cannot ride the
    /// four-word `U4` path the other kernels share.
    pub fn write_uniform6(&self, buf: &wgpu::Buffer, seq: u32, heads: u32, hd: u32, col: u32, row: u32) {
        self.gpu
            .queue
            .write_buffer(buf, 0, bytemuck::cast_slice(&[seq, heads, hd, col, row, 0u32, 0u32, 0u32]));
    }

    pub fn write_uniform(&self, buf: &wgpu::Buffer, a: u32, b: u32, c: u32, d: u32) {
        self.gpu
            .queue
            .write_buffer(buf, 0, bytemuck::bytes_of(&U4 { a, b, c, d }));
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
        let uni = self.uniform(U4 { a: rows, b: cols, c: valid, d: scale.to_bits() });
        let bg = self.bind2(&self.pipes.attn_sm, s, &uni);
        pass.set_pipeline(&self.pipes.attn_sm);
        pass.set_bind_group(0, &bg, &[]);
        // 8 rows per workgroup, see `ATTN_SM_WGSL`
        pass.dispatch_workgroups(rows.div_ceil(8), 1, 1);
    }

    pub fn bind_add(&self, c: &wgpu::Buffer, b: &wgpu::Buffer, uni: &wgpu::Buffer) -> wgpu::BindGroup {
        let layout = self.pipes.add.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: c.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: uni.as_entire_binding() },
            ],
        })
    }

    /// RoPE over a whole buffer. The encoder uses the prebuilt `shared_bg.rope_*`
    /// bind groups instead; this stays for the probes that own their own buffer.
    pub fn rope(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        cos: &wgpu::Buffer,
        sin: &wgpu::Buffer,
        seq: u32,
        heads: u32,
        hd: u32,
        col: u32,
        row_stride: u32,
    ) {
        let uni = self.uniform8([seq, heads, hd, col, row_stride, 0, 0, 0]);
        let bg = self.bind4(&self.pipes.rope, x, cos, sin, &uni);
        pass.set_pipeline(&self.pipes.rope);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((seq * heads * (hd / 2)).div_ceil(64), 1, 1);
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

    /// The published tiles must be the ones the selected config describes, otherwise
    /// a grid and its pipeline disagree.
    #[test]
    fn tiles_track_the_selected_configs() {
        let lin = select_linear_gemm_config(49_152, false, 16, false, true);
        let qk = select_strided_gemm_config(49_152, 8, 8, 16, false);
        let pv = select_strided_gemm_config(49_152, 8, 4, 16, false);
        let t = GemmTiles::from_configs(&lin, &qk, &pv);
        assert_eq!((t.linear_bm, t.linear_bn), (128, 128));
        assert_eq!((t.qk_bm, t.qk_bn), (128, 128));
        assert_eq!((t.pv_bm, t.pv_bn), (128, 64));
        // 380 rows, 8 heads: 3 row tiles of 128, one column tile of 128 for QK, one
        // column tile of 32-of-64 for PV.
        let (qk_g, pv_g) = t.attn(380, 8, 64);
        assert_eq!(qk_g, (3, 3, 8));
        assert_eq!(pv_g, (1, 3, 8));
        assert_eq!(t.linear_bn, super::super::gemm_wgsl::GEMM_BN);
    }

    /// On an adapter under the 16,896 B the tuned tile needs (the WebGPU floor is
    /// 16,384 B) every grid shrinks with the tile instead of overflowing.
    #[test]
    fn tiles_shrink_on_a_min_spec_adapter() {
        let lin = select_linear_gemm_config(16_000, false, 16, false, true);
        let qk = select_strided_gemm_config(16_000, 8, 8, 16, false);
        let pv = select_strided_gemm_config(16_000, 8, 4, 16, false);
        let t = GemmTiles::from_configs(&lin, &qk, &pv);
        assert_eq!((t.linear_bm, t.linear_bn), (64, 128));
        assert_eq!((t.qk_bm, t.qk_bn), (64, 64));
        assert_eq!((t.pv_bm, t.pv_bn), (128, 64));
        let (qk_g, pv_g) = t.attn(130, 8, 64);
        assert_eq!(qk_g, (130u32.div_ceil(64), 130u32.div_ceil(64), 8));
        assert_eq!(pv_g, (1, 130u32.div_ceil(128), 8));
    }
}
