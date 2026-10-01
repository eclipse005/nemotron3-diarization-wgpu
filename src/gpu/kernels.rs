//! Compute-kernel dispatch: pipelines, bind groups, uniform ring.
//!
//! [`Kernels`] owns the device and every pipeline, and hands out short-lived
//! bind groups plus uniform slots from a per-encoder ring so several dispatches
//! can share one command buffer without stomping each other's uniforms.

use super::device::Gpu;
use super::gemm_wgsl::{GEMM_BN, gemm_bm, gemm_strided_wgsl, gemm_wgsl, gemm_wgsl_t, gemm_wgsl_wide};
use crate::error::Result;

const WG_LN: u32 = 256;
const ATTN_WG: u32 = 64;
const MAX_ATTN_SEQ: u32 = 1024;

const LN_WGSL: &str = include_str!("shaders/ln.wgsl");
const UNARY_WGSL: &str = include_str!("shaders/unary.wgsl");
const ADD_WGSL: &str = include_str!("shaders/add.wgsl");
const ROPE_WGSL: &str = include_str!("shaders/rope.wgsl");
const ATTN_WGSL: &str = include_str!("shaders/attn.wgsl");
const ATTN_SM_WGSL: &str = include_str!("shaders/attn_sm.wgsl");
/// im2col for the head's kernel-3 sub-pixel conv: `A[t, ic*3 + j] = X[t-1+j, ic]`,
/// laid out to match `conv.weight` stored as `[hh*up, hh, 3]` so the conv becomes a
/// plain `[frames, hh*3, hh*up]` GEMM. The naive per-output-channel kernel this
/// replaces re-read the input once per output channel — about 2.4 GB of loads per
/// window — and was the single most expensive thing in the classification head.
const COL3_WGSL: &str = include_str!("shaders/col3.wgsl");
const CONV_WGSL: &str = include_str!("shaders/conv.wgsl");

/// A [`BindingResource`](wgpu::BindingResource) covering exactly `s`, for binding a
/// sub-range of a buffer (the fused q/k/v projections live side by side).
fn slice_binding<'a>(s: &'a wgpu::BufferSlice<'a>) -> wgpu::BindingResource<'a> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: s.buffer(),
        offset: s.offset(),
        size: std::num::NonZeroU64::new(s.size()),
    })
}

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

/// Argument bundle for [`Kernels::gemm_strided`].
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

pub struct Pipes {
    pub gemm: wgpu::ComputePipeline,
    /// The 64-row-row-tile instantiation, see `gemm_wave_bm`.
    pub gemm_m64: wgpu::ComputePipeline,
    pub gemm_n64: wgpu::ComputePipeline,
    pub gemm_strided: wgpu::ComputePipeline,
    pub ln: wgpu::ComputePipeline,
    pub unary: wgpu::ComputePipeline,
    pub add: wgpu::ComputePipeline,
    pub rope: wgpu::ComputePipeline,
    pub attn: wgpu::ComputePipeline,
    pub attn_sm: wgpu::ComputePipeline,
    pub conv: wgpu::ComputePipeline,
    pub col3: wgpu::ComputePipeline,
}

impl Pipes {
    fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            gemm: gpu.pipeline("gemm", &gemm_wgsl(), "gemm")?,
            // Same kernel at 64x128, selected per dispatch by `gemm_wave_bm`.
            gemm_m64: gpu.pipeline("gemm_m64", &gemm_wgsl_wide(), "gemm")?,
            // PV still runs the old 8x8 kernel: it reads `V` transposed, which the
            // 16x8 staging path does not cover, and its `k` is `seq`, which needs a
            // per-element k guard. It is ~1/6 of the tower, so the linear layers
            // went first.
            gemm_n64: gpu.pipeline("gemm_n64", &gemm_wgsl_t(8, 4, true, 0, false), "gemm")?,
            // The strided instantiation has its own operand/result strides, so
            // `DUMP_WGSL` (which prints the linear one) does not cover it.
            gemm_strided: {
                let src = gemm_strided_wgsl();
                if std::env::var_os("DUMP_STRIDED").is_some() {
                    eprintln!("===== gemm_strided =====\n{src}");
                }
                gpu.pipeline("gemm_strided", &src, "gemm")?
            },
            ln: gpu.pipeline("ln", LN_WGSL, "ln")?,
            unary: gpu.pipeline("unary", UNARY_WGSL, "unary")?,
            add: gpu.pipeline("add", ADD_WGSL, "add")?,
            rope: gpu.pipeline("rope", ROPE_WGSL, "rope")?,
            attn: gpu.pipeline("attn", ATTN_WGSL, "attn")?,
            attn_sm: gpu.pipeline("attn_sm", ATTN_SM_WGSL, "softmax_rows")?,
            conv: gpu.pipeline("conv", CONV_WGSL, "conv")?,
            col3: gpu.pipeline("col3", COL3_WGSL, "col3")?,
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
    uniforms16: Vec<wgpu::Buffer>,
    uni_used16: usize,
    dummy_bias: wgpu::Buffer,
}

impl Kernels {
    pub fn new() -> Result<Self> {
        let gpu = Gpu::new()?;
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
            uniforms16: Vec::new(),
            uni_used16: 0,
            dummy_bias,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn dummy_bias(&self) -> &wgpu::Buffer {
        &self.dummy_bias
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

    pub fn upload_new(&self, label: &str, data: &[f32]) -> wgpu::Buffer {
        let b = self.storage(label, data.len().max(4));
        self.gpu.upload_f32(&b, data);
        b
    }

    pub fn begin(&mut self) {
        self.uni_used = 0;
        self.uni_used8 = 0;
        self.uni_used16 = 0;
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

    fn uniform_g16(&mut self, u: G16) -> wgpu::Buffer {
        if self.uni_used16 >= self.uniforms16.len() {
            let n = self.uniforms16.len();
            self.uniforms16.push(self.gpu.storage(&format!("g{n}"), 12));
        }
        self.gpu
            .queue
            .write_buffer(&self.uniforms16[self.uni_used16], 0, bytemuck::bytes_of(&u));
        let i = self.uni_used16;
        self.uni_used16 += 1;
        self.uniforms16[i].clone()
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

    /// [`bind5`](Self::bind5) with `b0` and `b1` given as sub-ranges of buffers.
    pub fn bind5_slice<'x>(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::Buffer,
        b1: &wgpu::BufferSlice<'x>,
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
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: slice_binding(b1),
                },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b3.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: uni.as_entire_binding() },
            ],
        })
    }

    /// [`bind5`](Self::bind5) with both operands given as sub-ranges (QK^T).
    pub fn bind5_view<'x>(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::BufferSlice<'x>,
        b1: &wgpu::BufferSlice<'x>,
        b2: &wgpu::Buffer,
        b3: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = pipe.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: slice_binding(b0) },
                wgpu::BindGroupEntry { binding: 1, resource: slice_binding(b1) },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b3.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: uni.as_entire_binding() },
            ],
        })
    }

    /// [`bind4`](Self::bind4) with `b0` given as a sub-range of a buffer.
    pub fn bind4_slice<'x>(
        &self,
        pipe: &wgpu::ComputePipeline,
        b0: &wgpu::BufferSlice<'x>,
        b1: &wgpu::Buffer,
        b2: &wgpu::Buffer,
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let layout = pipe.get_bind_group_layout(0);
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slice_binding(b0),
                },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: uni.as_entire_binding() },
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

    /// `C[M,N] = A[M,K] @ W[N,K]^T (+ bias[N])`.
    pub fn gemm(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        c: &wgpu::Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        let has_bias = bias.is_some() as u32;
        let bias = bias.unwrap_or(&self.dummy_bias).clone();
        let uni = self.uniform(U4 { a: m, b: n, c: k, d: has_bias });
        let bg = self.bind5(&self.pipes.gemm, a, w, &bias, c, &uni);
        pass.set_pipeline(&self.pipes.gemm);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(GEMM_BN), m.div_ceil(gemm_bm()), 1);
    }

    /// QK^T / PV for one attention step. `narrow` picks the 128-wide tile (QK,
    /// which has `seq` output columns) over the 64-wide one (PV, which has
    /// `head_dim`).
    pub fn gemm_strided(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        narrow: bool,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
        p: StridedGemm,
    ) {
        let pipe = if narrow { self.pipes.gemm_n64.clone() } else { self.pipes.gemm_strided.clone() };
        let uni = self.uniform_g16(G16 {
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
        });
        let bg = self.bind5(&pipe, a, w, &self.dummy_bias, c, &uni);
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(p.gx, p.gy, p.gz);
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

    pub fn layer_norm(        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        b: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
    ) {
        let uni = self.uniform(U4 {
            a: cols,
            b: 1e-5f32.to_bits(),
            c: 0,
            d: 0,
        });
        let bg = self.bind5(&self.pipes.ln, x, w, b, y, &uni);
        pass.set_pipeline(&self.pipes.ln);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(rows, 1, 1);
    }

    /// `mode=0` GELU (erf), `mode=1` ReLU. In-place.
    pub fn unary(&mut self, pass: &mut wgpu::ComputePass<'_>, x: &wgpu::Buffer, n: u32, mode: u32) {
        let uni = self.uniform(U4 { a: n, b: mode, c: 0, d: 0 });
        let bg = self.bind2(&self.pipes.unary, x, &uni);
        pass.set_pipeline(&self.pipes.unary);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(WG_LN), 1, 1);
    }

    /// In-place `c[i] += b[i]`. `c` is read-write, `b` is read-only — wgpu
    /// forbids binding the same buffer as both in one dispatch.
    pub fn add(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        c: &wgpu::Buffer,
        b: &wgpu::Buffer,
        n: u32,
    ) {
        let uni = self.uniform(U4 { a: n, b: 0, c: 0, d: 0 });
        let bg = self.bind_add(c, b, &uni);
        pass.set_pipeline(&self.pipes.add);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(WG_LN), 1, 1);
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

    /// RoPE over a sub-range of `qkv` (q and k sit side by side in one buffer).
    pub fn rope_slice(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::BufferSlice<'_>,
        cos: &wgpu::Buffer,
        sin: &wgpu::Buffer,
        seq: u32,
        heads: u32,
        hd: u32,
        col: u32,
        row_stride: u32,
    ) {
        let uni = self.uniform8([seq, heads, hd, col, row_stride, 0, 0, 0]);
        let layout = self.pipes.rope.get_bind_group_layout(0);
        let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: slice_binding(x) },
                wgpu::BindGroupEntry { binding: 1, resource: cos.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sin.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: uni.as_entire_binding() },
            ],
        });
        pass.set_pipeline(&self.pipes.rope);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((seq * heads * (hd / 2)).div_ceil(64), 1, 1);
    }

    pub fn attn(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        q: &wgpu::Buffer,
        k: &wgpu::Buffer,
        v: &wgpu::Buffer,
        out: &wgpu::Buffer,
        seq: u32,
        heads: u32,
        hd: u32,
        valid: u32,
    ) {
        debug_assert!(seq <= MAX_ATTN_SEQ && hd == ATTN_WG);
        let uni = self.uniform(U4 { a: seq, b: heads, c: hd, d: valid });
        let bg = self.bind5(&self.pipes.attn, q, k, v, out, &uni);
        pass.set_pipeline(&self.pipes.attn);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(seq, heads, 1);
    }

    pub fn conv1d_k3(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        b: &wgpu::Buffer,
        y: &wgpu::Buffer,
        frames: u32,
        hh: u32,
        out_c: u32,
    ) {
        let uni = self.uniform(U4 { a: frames, b: hh, c: out_c, d: 0 });
        let bg = self.bind5(&self.pipes.conv, x, w, b, y, &uni);
        pass.set_pipeline(&self.pipes.conv);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(frames.div_ceil(8), out_c.div_ceil(8), 1);
    }

    /// `[frames, hh] -> [frames, hh*3]` im2col for the sub-pixel conv.
    pub fn col3(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        a: &wgpu::Buffer,
        frames: u32,
        hh: u32,
    ) {
        let uni = self.uniform(U4 { a: frames, b: hh, c: 0, d: 0 });
        let bg = self.bind3(&self.pipes.col3, x, a, &uni);
        pass.set_pipeline(&self.pipes.col3);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((frames * hh * 3).div_ceil(256), 1, 1);
    }

    pub fn submit(&self, enc: wgpu::CommandEncoder) {
        self.gpu.queue.submit([enc.finish()]);
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.gpu.device.create_command_encoder(&Default::default())
    }
}
