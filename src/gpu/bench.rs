//! Kernel-level benchmark and validation probes, driven by `gpu_check`.
//!
//! Not on the inference path: everything here exists to time one op class in
//! isolation (`bench_*`) or to diff one kernel against its CPU twin (`check_*`).
//! They hang off `GpuEngine` because they poke its buffers and bind groups
//! directly.
//!
//! Two assumptions changed in Stage 2 and are load-bearing for every probe here:
//!
//! * A linear weight is a `[K, N_pad]` buffer, not `[N, K]`. A probe that builds
//!   its own weight matrix has to run it through `Kernels::transpose_2d` first, or
//!   it is checking a kernel against the wrong layout.
//! * A linear GEMM carries its epilogue. `check_gemm_epi` runs all four on the same
//!   operands, and `bench_stages` dispatches exactly what `record_encode` does, so
//!   the `gelu` and `add` op classes cost 0 ms because they no longer exist.

use super::{
    attn_gemms, GpuEngine, P, S_ADD, S_ATTN, S_FC1, S_FC2, S_GELU, S_LN, S_O, S_PV, S_QK, S_QKV,
    S_ROPE, S_SM,
};
use super::flash_attn_wgsl::flash_attn_grid;
use super::gemm_wgsl::{GemmEpilogue, GemmTile};
use super::kernels::Kernels;
use crate::weights::Weights;

/// The GELU `erf` approximation, identical to the fragment the `Gelu` epilogue
/// emits, so a CPU reference can be compared at `1e-3` instead of at the error of
/// `tanh`-GELU.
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

/// Apply an epilogue on the CPU, exactly as the shader does.
fn apply_epi(ep: GemmEpilogue, acc: f32, residual: f32) -> f32 {
    match ep {
        GemmEpilogue::Plain => acc,
        GemmEpilogue::Relu => acc.max(0.0),
        GemmEpilogue::Gelu => {
            0.5 * acc * (1.0 + erf_as(acc * std::f32::consts::FRAC_1_SQRT_2))
        }
        GemmEpilogue::ResidualAdd => residual + acc,
    }
}

impl GpuEngine {
    pub fn warm_gpu(&mut self) {
        let h = self.cfg.hidden_size as u32;
        self.k.write_uniform(&self.unis.qkv, 380, 3 * h, h, 0);
        let t = std::time::Instant::now();
        while t.elapsed().as_secs_f64() < 2.0 {
            let mut enc = self.k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for _ in 0..16 {
                    self.k.linear(&mut pass, &self.layer_bg[0].qkv, 380, 3 * h, GemmEpilogue::Plain);
                }
            }
            self.k.submit(enc);
        }
        let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// One linear layer's GEMM timed in isolation.
    ///
    /// `n` selects which production bind group is used, so the operands are the real
    /// `[seq, k]` activation buffer and the real `[K, N_pad]` weight buffer:
    /// `n = 512` is `o`/`fc2`, `1536` is the packed `qkv`, `2048` is `fc1`. `k` is
    /// always `hidden`, which is the `k` of `qkv`, `o` and `fc1`.
    ///
    /// The tier is whatever `NEMOTRON_GEMM_TILE` or the auto rule picks, which is how
    /// the 128x64-vs-64x64 crossover was measured: run the binary twice with the
    /// forced tiers and compare.
    pub fn bench_gemm(&mut self, seq: u32, n: u32, ep: GemmEpilogue, iters: u32) -> (f64, f64) {
        let h = self.cfg.hidden_size as u32;
        let (bg, uni) = if n == 3 * h {
            (self.layer_bg[0].qkv.clone(), self.unis.qkv.clone())
        } else if n == self.cfg.intermediate_size as u32 {
            (self.layer_bg[0].fc1.clone(), self.unis.fc1.clone())
        } else {
            (self.layer_bg[0].o.clone(), self.unis.o.clone())
        };
        let has_bias = if n == 3 * h { 0 } else { 1 };
        self.k.write_uniform(&uni, seq, n, h, has_bias);
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for _ in 0..iters {
                self.k.linear(&mut pass, &bg, seq, n, ep);
            }
        }
        let t = std::time::Instant::now();
        self.k.submit(enc);
        let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let flop = 2.0 * seq as f64 * n as f64 * h as f64 * iters as f64;
        (ms, flop / (ms * 1e9))
    }

    /// The tile `bench_gemm` at `(seq, n)` would run, so a timing line can name it.
    pub fn linear_tile_of(&self, m: u32, n: u32) -> GemmTile {
        self.k.linear_tile(m, n)
    }

    /// `embed_mel` (whole recording) vs the per-window `embed_mel_range` calls that
    /// `run_offline` actually makes, on the same input. They have to agree
    /// **bit for bit**: the offline path was rewritten to embed one window at a time
    /// so that a long recording no longer needs a whole-recording buffer, and that is
    /// only safe if a window's rows are the same products the whole-file form would
    /// have produced. `win` is the window size, i.e. `chunk_length + chunk_right_context`.
    pub fn check_embed_range(&mut self, num_frames: usize, win: usize) -> (f64, bool) {
        let mels = self.cfg.num_mel_bins;
        let mel: Vec<f32> = (0..num_frames * mels)
            .map(|i| (i as f32 * 0.017).sin() * 0.5)
            .collect();
        let whole = self.embed_mel(&mel, num_frames).expect("whole embed");
        let groups = num_frames.div_ceil(self.sub);
        let mut ranged: Vec<f32> = Vec::with_capacity(groups * self.cfg.hidden_size);
        let mut lo = 0usize;
        while lo < groups {
            let hi = (lo + win).min(groups);
            ranged.extend_from_slice(&self.embed_mel_range(&mel, num_frames, lo, hi).expect("range embed"));
            lo = hi;
        }
        if whole.len() != ranged.len() {
            return (f64::INFINITY, false);
        }
        let mut worst = 0.0f64;
        for (a, b) in whole.iter().zip(&ranged) {
            worst = worst.max((*a as f64 - *b as f64).abs());
        }
        (worst, worst == 0.0)
    }

    /// Max abs difference between one fused linear GEMM and a plain CPU reference on
    /// deterministic inputs, at the tile the auto rule picks.
    pub fn check_gemm(&mut self, m: u32, n: u32, k: u32) -> f64 {
        self.check_gemm_epi(m, n, k, GemmEpilogue::Plain)
    }

    /// [`Self::check_gemm`] for one epilogue.
    pub fn check_gemm_epi(&mut self, m: u32, n: u32, k: u32, ep: GemmEpilogue) -> f64 {
        self.check_gemm_tile(m, n, k, ep, None)
    }

    /// The whole check with an explicitly forced tile, so the unit tests can cover
    /// every tier the device compiles rather than only the auto rule's choice.
    pub fn check_gemm_tile(
        &mut self,
        m: u32,
        n: u32,
        k: u32,
        ep: GemmEpilogue,
        tile: Option<GemmTile>,
    ) -> f64 {
        let val = |i: usize| (((i as f32 * 0.017).sin()) * 0.5 + ((i as f32 * 0.0031).cos())) as f32;
        let (mi, ni, ki) = (m as usize, n as usize, k as usize);
        let a: Vec<f32> = (0..mi * ki).map(val).collect();
        // `[N, K]` row-major, transposed on the GPU into the `[K, N_pad]` layout the
        // kernel actually consumes: this is the same call `load_with_device` makes.
        let wrow: Vec<f32> = (0..ni * ki).map(|i| val(i + 7)).collect();
        let bias: Vec<f32> = (0..ni).map(|i| val(i + 13) * 0.1).collect();
        let residual: Vec<f32> = if ep == GemmEpilogue::ResidualAdd {
            (0..mi * ni).map(|i| val(i + 29) * 0.5).collect()
        } else {
            Vec::new()
        };
        let abuf = self.k.upload_new("chk_a", &a);
        let wsrc = self.k.upload_new("chk_w", &wrow);
        let npad = (n + 3) & !3;
        let wbuf = self.k.storage("chk_wt", (ki * npad as usize) as usize);
        let bbuf = self.k.upload_new("chk_b", &bias);
        let cbuf = self.k.storage("chk_c", mi * ni);
        {
            let mut enc = self.k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                self.k.transpose_2d(&mut pass, &wsrc, &wbuf, n, k);
            }
            self.k.submit(enc);
        }
        if ep == GemmEpilogue::ResidualAdd {
            self.k.gpu().upload_f32(&cbuf, &residual);
        }
        self.k.write_uniform(&self.unis.chk, m, n, k, 1);
        let bg = self.k.bind_linear(&abuf, &wbuf, &bbuf, &cbuf, &self.unis.chk);
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            match tile {
                Some(t) => self.k.linear_with_tile(&mut pass, &bg, m, n, ep, t),
                None => self.k.linear(&mut pass, &bg, m, n, ep),
            }
        }
        self.k.submit(enc);
        let got = self.k.gpu().readback_f32(&cbuf, mi * ni).expect("gemm readback");
        let mut worst = 0.0f64;
        for i in 0..mi {
            for j in 0..ni {
                let mut acc = 0.0f32;
                for t in 0..ki {
                    acc += a[i * ki + t] * wrow[j * ki + t];
                }
                acc += bias[j];
                let want = apply_epi(ep, acc, residual.get(i * ni + j).copied().unwrap_or(0.0));
                let g = got[i * ni + j];
                let d = (g - want).abs() as f64;
                if std::env::var_os("GEMM_DUMP").is_some() && i < 8 && j < 8 {
                    println!("    C[{i},{j}] got {g:>12.5} want {want:>12.5}");
                }
                worst = worst.max(d);
            }
        }
        worst
    }

    /// `QK^T` for every head, checked against a CPU triple loop:
    /// `C[i,j] = sum_d A[i*hidden + h*hd + d] * W[j*hidden + h*hd + d]`, with the
    /// head index riding in `workgroup_id.z` through `a_zs`/`w_zs`/`c_zs`. This
    /// path shares no code with `check_gemm` -- it is the strided instantiation
    /// with `k == head_dim` -- so it has to be checked on its own.
    pub fn check_gemm_qk(&mut self, seq: u32, heads: u32, hd: u32, hidden: u32) -> f64 {
        let val = |i: usize| (((i as f32 * 0.017).sin()) * 0.5 + ((i as f32 * 0.0031).cos())) as f32;
        let nn = (seq as usize) * (hidden as usize);
        let a: Vec<f32> = (0..nn).map(val).collect();
        let w: Vec<f32> = (0..nn).map(|i| val(i + 5)).collect();
        // Same packed `[seq, 3*hidden]` buffer the encoder produces, so the block
        // column offsets and the `3*hidden` row stride are exercised here rather
        // than only in production.
        let hn = nn / seq as usize;
        let mut aw = vec![0f32; 3 * nn];
        for i in 0..seq as usize {
            let (r, src) = (i * 3 * hn, i * hn);
            aw[r..r + hn].copy_from_slice(&a[src..src + hn]);
            aw[r + hn..r + 2 * hn].copy_from_slice(&w[src..src + hn]);
        }
        let qkvbuf = self.k.upload_new("chk_qkv", &aw);
        let cbuf = self.k.storage("chk_qc", (heads * seq * seq) as usize);
        let (qk, _) = attn_gemms(seq, heads, hd, hidden, self.k.tiles());
        self.k.write_uniform_g16(&self.unis.attn_qk, &qk);
        self.ensure_fallback_attn().expect("3-dispatch attention");
        let p = self.fallback_pipes().gemm_strided.clone();
        let bg = self.k.bind5(&p, &qkvbuf, &qkvbuf, &qkvbuf, &cbuf, &self.unis.attn_qk);
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(qk.gx, qk.gy, qk.gz);
        }
        self.k.submit(enc);
        let got = self.k.gpu().readback_f32(&cbuf, (heads * seq * seq) as usize).expect("qk readback");
        let mut worst = 0.0f64;
        let (mut wh, mut wi, mut wj) = (0usize, 0usize, 0usize);
        let mut bad = 0usize;
        let mut first: Vec<String> = Vec::new();
        for h in 0..heads as usize {
            for i in 0..seq as usize {
                for j in 0..seq as usize {
                    let mut acc = 0.0f32;
                    for d in 0..hd as usize {
                        acc += a[i * hidden as usize + h * hd as usize + d]
                            * w[j * hidden as usize + h * hd as usize + d];
                    }
                    let g = got[(h * seq as usize + i) * seq as usize + j];
                    let e = (g - acc).abs() as f64;
                    if e > worst {
                        worst = e;
                        wh = h; wi = i; wj = j;
                    }
                    if e > 1e-3 {
                        bad += 1;
                        if first.len() < 6 {
                            first.push(format!("h{h} i{i} j{j} got {g:.3} want {acc:.3}"));
                        }
                    }
                }
            }
        }
        if std::env::var_os("GEMM_DUMP").is_some() {
            println!("    qk seq={seq}: {bad} bad of {}, worst {:.3} at h{wh} i{wi} j{wj}",
                     (seq * seq * heads) as usize, worst);
            for l in first.iter() { println!("      {l}"); }
        }
        worst
    }

    /// `P V` for every head: `C[i,h,d] = sum_t S[h,i,t] * V[t,h,d]`. The strided
    /// config expresses this as a `m=seq, n=hd, k=seq` GEMM whose `w` operand has
    /// `w_rs = 1` and `w_cs = hidden`, i.e. V is read transposed, and whose result
    /// lands back in the V buffer (`c_rs = hidden`, `c_zs = hd`).
    pub fn check_gemm_pv(&mut self, seq: u32, heads: u32, hd: u32, hidden: u32) -> f64 {
        let val = |i: usize| (((i as f32 * 0.021).sin()) * 0.5) as f32;
        let sv = (0..(heads * seq * seq) as usize).map(|i| val(i + 3) * 0.1).collect::<Vec<f32>>();
        let vv: Vec<f32> = (0..(seq as usize * hidden as usize)).map(val).collect();
        let nn = (seq as usize) * (hidden as usize);
        let mut vv3 = vec![0f32; 3 * nn];
        let hn = nn / seq as usize;
        for i in 0..seq as usize {
            vv3[i * 3 * hn + 2 * hn..(i + 1) * 3 * hn].copy_from_slice(&vv[i * hn..(i + 1) * hn]);
        }
        let sbuf = self.k.upload_new("chk_ps", &sv);
        let vbuf = self.k.upload_new("chk_pv", &vv3);
        let cbuf = self.k.storage("chk_pc", (seq * hidden) as usize);
        {
            let mut enc = self.k.encoder();
            enc.copy_buffer_to_buffer(&vbuf, (2 * nn * 4) as u64, &cbuf, 0, (seq * hidden) as u64 * 4);
            self.k.submit(enc);
        }
        let (_, pv) = attn_gemms(seq, heads, hd, hidden, self.k.tiles());
        self.k.write_uniform_g16(&self.unis.attn_pv, &pv);
        self.ensure_fallback_attn().expect("3-dispatch attention");
        let p = self.fallback_pipes().gemm_n64.clone();
        let bg = self.k.bind5(&p, &sbuf, &vbuf, &vbuf, &cbuf, &self.unis.attn_pv);
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(pv.gx, pv.gy, pv.gz);
        }
        self.k.submit(enc);
        let got = self.k.gpu().readback_f32(&cbuf, (seq * hidden) as usize).expect("pv readback");
        let mut worst = 0.0f64;
        for h in 0..heads as usize {
            for i in 0..seq as usize {
                for d in 0..hd as usize {
                    let mut acc = 0.0f32;
                    for t in 0..seq as usize {
                        acc += sv[(h * seq as usize + i) * seq as usize + t]
                            * vv[t * hidden as usize + h * hd as usize + d];
                    }
                    let g = got[i * hidden as usize + h * hd as usize + d];
                    worst = worst.max((g - acc).abs() as f64);
                }
            }
        }
        worst
    }

    /// Cost of a single submit, separated from the work inside it. `GPU_PROFILE`
    /// on the streaming modes shows ~40 ms inside `device.poll(wait)` per window
    /// that barely moves between seq=4 and seq=19, and `bench_stages` shows the
    /// same constant while the tower count changes 40x — so the floor is per
    /// submit. This measures it directly: empty submits, one trivial dispatch, and
    /// a repeated trivial dispatch to separate per-submit from per-dispatch cost.
    pub fn probe_submit_cost(&mut self) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        let n = 8usize;
        // The trivial dispatch this probe repeats uses the `attn_sm` pipeline, which
        // only exists on the 3-dispatch path (and only on demand under
        // FlashAttention).
        self.ensure_fallback_attn().expect("3-dispatch attention");
        let sm_p = self.fallback_pipes().attn_sm.clone();
        let sm_bg = self.fallback_bg().sm.clone();
        let t = std::time::Instant::now();
        for _ in 0..n {
            let enc = self.k.encoder();
            self.k.submit(enc);
            let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
        }
        out.push(("empty submit".to_string(), t.elapsed().as_secs_f64() * 1e3 / n as f64));
        let t = std::time::Instant::now();
        for _ in 0..n {
            let mut enc = self.k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&sm_p);
                pass.set_bind_group(0, &sm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            self.k.submit(enc);
            let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
        }
        out.push(("1 trivial dispatch".to_string(), t.elapsed().as_secs_f64() * 1e3 / n as f64));
        // Is the floor per-dispatch? Same pipeline and bind group repeated, so any
        // growth here is wgpu/Vulkan's per-dispatch cost (pipeline barrier between
        // passes that share a buffer), not the kernel.
        for reps in [1usize, 4, 16, 64, 256] {
            let m = 4usize;
            let t = std::time::Instant::now();
            for _ in 0..m {
                let mut enc = self.k.encoder();
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&sm_p);
                    pass.set_bind_group(0, &sm_bg, &[]);
                    for _ in 0..reps {
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
                self.k.submit(enc);
                let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
            }
            let per = t.elapsed().as_secs_f64() * 1e3 / m as f64;
            out.push((format!("{reps} trivial dispatches"), per));
        }
        for seq in [8u32, 64, 380] {
            let t = std::time::Instant::now();
            for _ in 0..n {
                let _ = self.bench_stages(seq, seq, 0xFFFF, 1);
            }
            out.push((format!("1 tower seq={seq}"), t.elapsed().as_secs_f64() * 1e3 / n as f64));
        }
        out
    }

    /// Max abs difference between the in-place scaled softmax and a plain CPU
    /// reference on deterministic rows. `valid < cols` also checks that the masked
    /// tail is zeroed, and `valid == 0` that a fully masked row cannot produce NaN.
    pub fn check_attn_softmax(&mut self, rows: u32, cols: u32, valid: u32) -> f64 {
        self.ensure_fallback_attn().expect("3-dispatch attention");
        let data: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (((i as f32 * 0.021).sin()) * 3.0) as f32)
            .collect();
        let s = self.k.upload_new("chk_s", &data);
        let scale = 1.0 / 8.0f32;
        self.k.begin();
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k.attn_softmax(&mut pass, &s, rows, cols, valid, scale);
        }
        self.k.submit(enc);
        let got = self.k.gpu().readback_f32(&s, (rows * cols) as usize).expect("softmax readback");
        let mut worst = 0.0f64;
        for r in 0..rows as usize {
            let base = r * cols as usize;
            let mut mx = f32::NEG_INFINITY;
            for j in 0..valid as usize {
                mx = mx.max(data[base + j]);
            }
            let mut sum = 0.0f32;
            let mut want = vec![0.0f32; cols as usize];
            for j in 0..valid as usize {
                let e = ((data[base + j] - mx) * scale).exp();
                want[j] = e;
                sum += e;
            }
            // `valid == 0` leaves the whole row masked: the kernel must emit zeros,
            // not `0/0`.
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for j in 0..valid as usize {
                want[j] *= inv;
            }
            for j in 0..cols as usize {
                worst = worst.max((got[base + j] - want[j]).abs() as f64);
            }
        }
        worst
    }

    /// Can two independent GEMM dispatches in one pass actually overlap?
    ///
    /// This decides whether windows can be run concurrently. Vulkan guarantees a
    /// *memory* dependency between dispatches in a command buffer but not an
    /// *execution* one, so dispatches that touch disjoint buffers should be free
    /// to overlap -- and a `n = 512` GEMM only puts 8 workgroups on 6 SMs, leaving
    /// room for a second one. Three timings settle it:
    ///   solo  : one dispatch
    ///   pair  : two dispatches, disjoint buffers, one pass
    ///   chain : two dispatches, real data dependency, one pass
    /// If `pair` lands near `solo` and well under `chain`, overlap is real.
    pub fn probe_dispatch_concurrency(&mut self, seq: u32) -> (f64, f64, f64) {
        let h = self.cfg.hidden_size;
        let n = h as u32;
        let iters = 60;
        let val = |i: usize| ((i as f32 * 0.013).sin()) as f32;
        let a: Vec<f32> = (0..(seq as usize) * h as usize).map(val).collect();
        let wrow: Vec<f32> = (0..(h * h) as usize).map(val).collect();
        let npad = (n + 3) & !3;
        let wsrc = self.k.upload_new("cc_w", &wrow);
        let w = self.k.storage("cc_wt", h * npad as usize);
        {
            let mut enc = self.k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                self.k.transpose_2d(&mut pass, &wsrc, &w, n, n);
            }
            self.k.submit(enc);
        }
        let a1 = self.k.upload_new("cc_a1", &a);
        let a2 = self.k.upload_new("cc_a2", &a);
        let c1 = self.k.storage("cc_c1", seq as usize * h);
        let c2 = self.k.storage("cc_c2", seq as usize * h);
        self.k.write_uniform(&self.unis.chk, seq, n, n, 0);
        let b1 = self.k.bind_linear(&a1, &w, &self.k.dummy_bias(), &c1, &self.unis.chk);
        let b2 = self.k.bind_linear(&a2, &w, &self.k.dummy_bias(), &c2, &self.unis.chk);
        let c3 = self.k.storage("cc_c3", seq as usize * h);
        let b3 = self.k.bind_linear(&c1, &w, &self.k.dummy_bias(), &c3, &self.unis.chk);

        let run = |pass: &mut dyn FnMut(&mut wgpu::ComputePass)| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut enc = self.k.encoder();
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    for _ in 0..iters {
                        pass(&mut cp);
                    }
                }
                let t = std::time::Instant::now();
                self.k.submit(enc);
                let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            best
        };
        let ep = GemmEpilogue::Plain;
        let solo = run(&mut |cp: &mut wgpu::ComputePass| {
            self.k.linear(cp, &b1, seq, n, ep);
        });
        let pair = run(&mut |cp: &mut wgpu::ComputePass| {
            self.k.linear(cp, &b1, seq, n, ep);
            self.k.linear(cp, &b2, seq, n, ep);
        });
        let chain = run(&mut |cp: &mut wgpu::ComputePass| {
            self.k.linear(cp, &b1, seq, n, ep);
            self.k.linear(cp, &b3, seq, n, ep);
        });
        (solo, pair, chain)
    }

    /// Max abs difference between the packed QKV projection and three independent
    /// CPU projections of the same layer.
    ///
    /// This is the only check that covers the *assembly*, not just the kernel: the
    /// `n = 3*hidden` GEMM, the row-concatenation and GPU transpose of the three
    /// weight tensors, and the column-block layout the rest of the encoder indexes
    /// into all have to be right simultaneously. `GEMM_CHECK` pins the kernel at
    /// whatever `n` it is given (and never saw 1536), `ATTN_GEMM_CHECK` feeds the
    /// strided kernels a buffer it packed itself, and `ROPE_CHECK` owns its own
    /// buffer -- so when this merge was first done, every one of them was green
    /// while the encoder read the wrong halves.
    pub fn check_qkv(&mut self, seq: u32, w: &Weights) -> f64 {
        let h = self.cfg.hidden_size;
        let pfx = format!("{P}.layers.0.self_attn");
        let val = |i: usize| (((i as f32 * 0.017).sin()) * 0.5 + ((i as f32 * 0.0031).cos())) as f32;
        let a: Vec<f32> = (0..(seq as usize * h)).map(val).collect();
        let abuf = self.k.upload_new("chk_qkv_a", &a);
        self.k.write_uniform(&self.unis.qkv, seq, 3 * h as u32, h as u32, 0);
        let bg = self.k.bind_linear(
            &abuf,
            &self.layers[0].qkv.w,
            &self.k.dummy_bias(),
            &self.scratch.qkv,
            &self.unis.qkv,
        );
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k
                .linear(&mut pass, &bg, seq, 3 * h as u32, GemmEpilogue::Plain);
        }
        self.k.submit(enc);
        let got = self
            .k
            .gpu()
            .readback_f32(&self.scratch.qkv, seq as usize * 3 * h)
            .expect("qkv readback");
        // CPU: each of the three source tensors, placed at its own column block.
        let mut worst = 0.0f64;
        let mut bad_block = [0usize; 3];
        for (blk, which) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            let t = w.tensor(&format!("{pfx}.{which}.weight"), &[h, h]).expect("qkv weight");
            for i in 0..seq as usize {
                for j in 0..h {
                    let mut acc = 0.0f32;
                    for kk in 0..h {
                        acc += a[i * h + kk] * t[j * h + kk];
                    }
                    let d = (got[i * 3 * h + blk * h + j] - acc).abs() as f64;
                    if d > 1e-3 {
                        bad_block[blk] += 1;
                    }
                    worst = worst.max(d);
                }
            }
        }
        let per = (seq as usize) * h;
        if worst > 1e-3 {
            eprintln!(
                "    qkv block errors: q {}/{} k {}/{} v {}/{}",
                bad_block[0], per, bad_block[1], per, bad_block[2], per
            );
        }
        worst
    }

    /// QKV -> rope_qk -> QK -> softmax -> PV on the *production* bind groups, against
    /// a CPU reference built from the same layer weights.
    ///
    /// The individual pieces are each covered elsewhere and were all green when the
    /// packed-QKV merge first broke the encoder end to end: `QKV_CHECK` covers the
    /// merged GEMM, `ROPE_CHECK` covers both blocks (on its own buffer) and
    /// `ATTN_GEMM_CHECK` covers both strided kernels (on a buffer it packed itself).
    /// What none of them crosses is the *composition* -- the same weights, the same
    /// offsets, the same bind groups the encoder uses. This does.
    pub fn check_attn_chain(&mut self, seq: u32, w: &Weights) -> f64 {
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads as u32;
        let hd = h as u32 / nh;
        let sq = seq as usize;
        let pfx = format!("{P}.layers.0.self_attn");
        let val = |i: usize| (((i as f32 * 0.017).sin()) * 0.5 + ((i as f32 * 0.0031).cos())) as f32;
        let a: Vec<f32> = (0..sq * h).map(val).collect();

        // ---- CPU reference: Q, K, V from the three source tensors
        let mut q = vec![0f32; sq * h];
        let mut k = vec![0f32; sq * h];
        let mut v = vec![0f32; sq * h];
        for (blk, dst) in [&mut q, &mut k, &mut v].into_iter().enumerate() {
            let which = ["q_proj", "k_proj", "v_proj"][blk];
            let t = w.tensor(&format!("{pfx}.{which}.weight"), &[h, h]).expect("attn chain weight");
            for i in 0..sq {
                for j in 0..h {
                    let mut acc = 0f32;
                    for kk in 0..h {
                        acc += a[i * h + kk] * t[j * h + kk];
                    }
                    dst[i * h + j] = acc;
                }
            }
        }
        let q_raw = q.clone();
        let k_raw = k.clone();
        // rope on Q and K only (V is not rotated)
        let half = hd as usize / 2;
        for src in [&mut q, &mut k] {
            for t in 0..sq {
                for hd_i in 0..nh as usize {
                    for i in 0..half {
                        let b = t * h + hd_i * hd as usize + i;
                        let c = t * hd as usize + i;
                        let x1 = src[b];
                        let x2 = src[b + half];
                        src[b] = x1 * self.cos_data[c] - x2 * self.sin_data[c];
                        src[b + half] = x2 * self.cos_data[c + half] + x1 * self.sin_data[c + half];
                    }
                }
            }
        }
        // attention
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut want = vec![0f32; sq * h];
        let mut sc = vec![0f32; sq];
        for z in 0..nh as usize {
            for i in 0..sq {
                let mut mx = f32::NEG_INFINITY;
                for j in 0..sq {
                    let mut acc = 0f32;
                    for d in 0..hd as usize {
                        acc += q[i * h + z * hd as usize + d] * k[j * h + z * hd as usize + d];
                    }
                    sc[j] = acc * scale;
                    if sc[j] > mx {
                        mx = sc[j];
                    }
                }
                let mut sum = 0f32;
                for j in 0..sq {
                    sc[j] = (sc[j] - mx).exp();
                    sum += sc[j];
                }
                for d in 0..hd as usize {
                    let mut acc = 0f32;
                    for j in 0..sq {
                        acc += sc[j] / sum * v[j * h + z * hd as usize + d];
                    }
                    want[i * h + z * hd as usize + d] = acc;
                }
            }
        }

        // ---- GPU: the production chain
        self.k.gpu().upload_f32(&self.scratch.n, &a);
        self.k.write_uniform(&self.unis.qkv, seq, 3 * h as u32, h as u32, 0);
        self.k.write_uniform8(&self.unis.rope_qk, [seq, nh, hd, h as u32, 3 * h as u32, 0, 0, 0]);
        let diff = |got: &[f32], want: &[f32]| -> f64 {
            got.iter().zip(want).map(|(g, wv)| (*g - *wv).abs() as f64).fold(0.0, f64::max)
        };
        // Separate submits so each stage can be bisected: with everything in one
        // pass, reading back after the fact only tells you the composition is
        // wrong, not which link is.
        self.k.gpu().upload_f32(&self.scratch.n, &a);
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k
                .linear(&mut pass, &self.layer_bg[0].qkv, seq, 3 * h as u32, GemmEpilogue::Plain);
        }
        self.k.submit(enc);
        // The GEMM writes `[seq, 3*h]` row-major, so the three blocks are
        // interleaved *within* each row, not concatenated. Stacking whole
        // matrices is the same values in the wrong order and reads as a huge
        // mismatch that looks exactly like a kernel bug.
        let interleave = |a: &[f32], b: &[f32], c: &[f32]| -> Vec<f32> {
            let mut o = vec![0f32; sq * 3 * h];
            for i in 0..sq {
                o[i * 3 * h..i * 3 * h + h].copy_from_slice(&a[i * h..(i + 1) * h]);
                o[i * 3 * h + h..i * 3 * h + 2 * h].copy_from_slice(&b[i * h..(i + 1) * h]);
                o[i * 3 * h + 2 * h..i * 3 * h + 3 * h].copy_from_slice(&c[i * h..(i + 1) * h]);
            }
            o
        };
        let packed = interleave(&q_raw, &k_raw, &v);
        let d_qkv = diff(
            &self.k.gpu().readback_f32(&self.scratch.qkv, sq * 3 * h).expect("qkv stage"),
            &packed,
        );

        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k.rope_qk(
                &mut pass,
                &self.scratch.qkv,
                &self.scratch.cos,
                &self.scratch.sin,
                seq,
                nh,
                hd,
                h as u32,
                3 * h as u32,
            );
        }
        self.k.submit(enc);
        let roped = interleave(&q, &k, &v);
        let d_rope = diff(
            &self.k.gpu().readback_f32(&self.scratch.qkv, sq * 3 * h).expect("rope stage"),
            &roped,
        );

        // The attention stage under whichever path this device runs: `ATTN_CHAIN_CHECK`
        // has to cover the kernel production dispatches, not the one the probe prefers.
        let d_attn;
        if let Some((fcfg, pipe)) = self.k.flash_attn() {
            self.k.write_uniform8(
                &self.unis.flash,
                [seq, seq, nh, h as u32, scale.to_bits(), 0, 0, 0],
            );
            let fg = flash_attn_grid(fcfg, seq, nh);
            let mut enc = self.k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, self.shared_bg.flash.as_ref().expect("flash bind group"), &[]);
                pass.dispatch_workgroups(fg.0, fg.1, fg.2);
            }
            self.k.submit(enc);
            d_attn = diff(
                &self.k.gpu().readback_f32(&self.scratch.ctx, sq * h).expect("flash stage"),
                &want,
            );
            println!(
                "      stage qkv {d_qkv:.3e} | rope {d_rope:.3e} | flash_attn ({}x{}, {}) {d_attn:.3e}",
                fcfg.bq, fcfg.bk, "one dispatch"
            );
            return d_attn;
        }
        self.ensure_fallback_attn().expect("3-dispatch attention");
        let (qk, pv) = attn_gemms(seq, nh, hd, h as u32, self.k.tiles());
        self.k.write_uniform_g16(&self.unis.attn_qk, &qk);
        self.k.write_uniform_g16(&self.unis.attn_pv, &pv);
        self.k.write_uniform(&self.unis.attn_sm, seq * nh, seq, seq, scale.to_bits());
        let (fb_pipes, fb_bg) = (
            (
                self.fallback_pipes().gemm_strided.clone(),
                self.fallback_pipes().attn_sm.clone(),
                self.fallback_pipes().gemm_n64.clone(),
            ),
            (
                self.fallback_bg().qk.clone(),
                self.fallback_bg().sm.clone(),
                self.fallback_bg().pv.clone(),
            ),
        );
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&fb_pipes.0);
            pass.set_bind_group(0, &fb_bg.0, &[]);
            pass.dispatch_workgroups(qk.gx, qk.gy, qk.gz);
        }
        self.k.submit(enc);
        let gs = self
            .k
            .gpu()
            .readback_f32(self.scores_buf(), nh as usize * sq * sq)
            .expect("scores stage");
        // reference must match whatever the GPU actually holds at this point
        let (qr, kr): (&Vec<f32>, &Vec<f32>) = (&q, &k);
        let mut d_scores = 0.0f64;
        for z in 0..nh as usize {
            for i in 0..sq.min(8) {
                for j in 0..sq {
                    let mut acc = 0f32;
                    for dd in 0..hd as usize {
                        acc += qr[i * h + z * hd as usize + dd] * kr[j * h + z * hd as usize + dd];
                    }
                    // QK emits the *raw* dot product; the 1/sqrt(d) scale is applied
                    // by the softmax stage, not here.
                    d_scores = d_scores.max((gs[z * sq * sq + i * sq + j] - acc).abs() as f64);
                }
            }
        }
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&fb_pipes.1);
            pass.set_bind_group(0, &fb_bg.1, &[]);
            pass.dispatch_workgroups(self.k.attn_softmax_grid(seq * nh), 1, 1);
            pass.set_pipeline(&fb_pipes.2);
            pass.set_bind_group(0, &fb_bg.2, &[]);
            pass.dispatch_workgroups(pv.gx, pv.gy, pv.gz);
        }
        self.k.submit(enc);
        d_attn = diff(
            &self.k.gpu().readback_f32(&self.scratch.ctx, sq * h).expect("attn stage"),
            &want,
        );
        println!("      stage qkv {d_qkv:.3e} | rope {d_rope:.3e} | qk {d_scores:.3e} | attn {d_attn:.3e}");
        d_attn
    }

    /// Max abs difference between the single-dispatch Q+K RoPE and the CPU formula on
    /// deterministic input, plus the number of elements the kernel did not rewrite.
    ///
    /// The buffer is the packed `[seq, 3*hidden]` QKV layout the encoder produces, and
    /// the check is three-sided: Q rotated, K rotated, and **V byte-identical** — a
    /// fused kernel that rotated the V block too would still match a Q/K-only
    /// reference on the first two blocks.
    pub fn check_rope(&mut self, seq: u32) -> (f64, f64) {
        let nh = self.cfg.num_attention_heads as u32;
        let hd = (self.cfg.hidden_size / self.cfg.num_attention_heads) as u32;
        let h = self.cfg.hidden_size as u32;
        let half = hd / 2;
        let hn = h as usize;
        let rows = seq as usize;
        let rs = 3 * hn;
        let data: Vec<f32> = (0..rows * rs)
            .map(|i| {
                let blk = (i % rs) / hn;
                ((i as f32 * 0.013).sin() + blk as f32 * 0.5) as f32
            })
            .collect();
        let x = self.k.upload_new("chk_x", &data);
        self.k.begin();
        let mut enc = self.k.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.k.rope_qk(
                &mut pass,
                &x,
                &self.scratch.cos,
                &self.scratch.sin,
                seq,
                nh,
                hd,
                h,
                rs as u32,
            );
        }
        self.k.submit(enc);
        let got = self.k.gpu().readback_f32(&x, rows * rs).expect("rope readback");
        let mut worst = 0.0f64;
        let mut untouched_v = 0.0f64;
        let mut unwritten = 0usize;
        for t in 0..seq as usize {
            let c = t * hd as usize;
            for hd_i in 0..nh as usize {
                let row = t * rs + hd_i * hd as usize;
                for i in 0..half as usize {
                    for blk in [0usize, hn] {
                        let b = row + blk + i;
                        let x1 = data[b];
                        let x2 = data[b + half as usize];
                        let w0 = x1 * self.cos_data[c + i] - x2 * self.sin_data[c + i];
                        let w1 = x2 * self.cos_data[c + half as usize + i]
                            + x1 * self.sin_data[c + half as usize + i];
                        if !w0.is_finite() {
                            continue;
                        }
                        worst = worst
                            .max((got[b] - w0).abs() as f64)
                            .max((got[b + half as usize] - w1).abs() as f64);
                        if (got[b] - x1).abs() < 1e-9 && (got[b + half as usize] - x2).abs() < 1e-9 {
                            unwritten += 1;
                        }
                    }
                }
                // V block: `rope` never touches it.
                for i in 0..hd as usize {
                    let b = row + 2 * hn + i;
                    untouched_v = untouched_v.max((got[b] - data[b]).abs() as f64);
                }
            }
        }
        (worst.max(untouched_v), unwritten as f64)
    }

    /// Wall time of one tower at `seq`, with only the op classes in `mask`
    /// dispatched `iters` times. Omitting a class leaves its buffers at whatever the
    /// previous run left there, so the remaining classes still see the same memory
    /// traffic and the same shapes — the delta between two masks is the cost of the
    /// class that was added, not of everything downstream changing.
    ///
    /// The dispatch sequence is exactly `record_encode`'s, which is why `S_GELU` and
    /// `S_ADD` dispatch nothing: `gelu` and the residual adds are epilogues of the
    /// GEMM that produces their input, so they have no dispatch of their own. Their
    /// bits stay in the mask so `gpu_check` can keep reporting `0.0 ms` for them
    /// instead of silently dropping the classes.
    pub fn bench_stages(&mut self, seq: u32, valid: u32, mask: u32, iters: u32) -> f64 {
        let h = self.cfg.hidden_size as u32;
        let inter = self.cfg.intermediate_size as u32;
        let nh = self.cfg.num_attention_heads as u32;
        let hd = (self.cfg.hidden_size / self.cfg.num_attention_heads) as u32;
        self.k.write_uniform(&self.unis.qkv, seq, 3 * h, h, 0);
        self.k.write_uniform(&self.unis.o, seq, h, h, 1);
        self.k.write_uniform(&self.unis.fc1, seq, inter, h, 1);
        self.k.write_uniform(&self.unis.fc2, seq, h, inter, 1);
        self.k.write_uniform(&self.unis.ln, h, 1e-5f32.to_bits(), 0, 0);
        self.k.write_uniform8(&self.unis.rope_qk, [seq, nh, hd, h, 3 * h, 0, 0, 0]);
        let rope_g = Kernels::rope_qk_grid(seq, nh, hd);
        // Which attention path this device runs. Under FlashAttention-2 the whole
        // attention step is one dispatch, so `S_QK` is the bit that switches it on and
        // `S_ATTN` still means exactly "the attention work"; `S_SM`/`S_PV` dispatch
        // nothing because those kernels do not exist. `ATTN_BENCH` prints accordingly.
        let flash = self
            .k
            .flash_attn()
            .map(|(fcfg, pipe)| (flash_attn_grid(fcfg, seq, nh), pipe.clone()));
        let mut sm_g = 0u32;
        let (mut qk, mut pv) = (None, None);
        if flash.is_some() {
            self.k.write_uniform8(
                &self.unis.flash,
                [seq, valid, nh, h, (1.0 / (hd as f32).sqrt()).to_bits(), 0, 0, 0],
            );
        } else {
            self.ensure_fallback_attn().expect("3-dispatch attention");
            sm_g = self.k.attn_softmax_grid(seq * nh);
            let (a, b) = attn_gemms(seq, nh, hd, h, self.k.tiles());
            self.k.write_uniform_g16(&self.unis.attn_qk, &a);
            self.k.write_uniform_g16(&self.unis.attn_pv, &b);
            self.k.write_uniform(
                &self.unis.attn_sm,
                seq * nh,
                seq,
                valid,
                (1.0 / (hd as f32).sqrt()).to_bits(),
            );
            qk = Some(a);
            pv = Some(b);
        }
        // One submit per iteration, not `iters` towers in one command buffer: this
        // keeps each submit shaped like production (a tower is always submitted on
        // its own) and keeps the command buffer well under any driver limit.
        let t = std::time::Instant::now();
        for _ in 0..iters {
            let mut enc = self.k.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                if mask & S_LN != 0 {
                    self.k.ln_rows(&mut pass, &self.shared_bg.input_ln, seq);
                }
                for i in 0..self.layer_bg.len() {
                    let b = &self.layer_bg[i];
                    if mask & S_LN != 0 {
                        self.k.ln_rows(&mut pass, &b.ln1, seq);
                    }
                    if mask & S_QKV != 0 {
                        self.k.linear(&mut pass, &b.qkv, seq, 3 * h, GemmEpilogue::Plain);
                    }
                    if mask & S_ROPE != 0 {
                        pass.set_pipeline(&self.k.pipes().rope_qk);
                        pass.set_bind_group(0, &self.shared_bg.rope_qk, &[]);
                        pass.dispatch_workgroups(rope_g, 1, 1);
                    }
                    if let Some((fg, pipe)) = &flash {
                        if mask & S_ATTN != 0 {
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(
                                0,
                                self.shared_bg.flash.as_ref().expect("flash bind group"),
                                &[],
                            );
                            pass.dispatch_workgroups(fg.0, fg.1, fg.2);
                        }
                    } else {
                        let fb = self
                            .shared_bg
                            .fallback
                            .as_ref()
                            .expect("3-dispatch attention bind groups");
                        let pipes = self.k.pipes().fallback_pipes();
                        if mask & S_QK != 0 {
                            let qk = qk.as_ref().expect("qk uniform");
                            pass.set_pipeline(&pipes.gemm_strided);
                            pass.set_bind_group(0, &fb.qk, &[]);
                            pass.dispatch_workgroups(qk.gx, qk.gy, qk.gz);
                        }
                        if mask & S_SM != 0 {
                            pass.set_pipeline(&pipes.attn_sm);
                            pass.set_bind_group(0, &fb.sm, &[]);
                            pass.dispatch_workgroups(sm_g, 1, 1);
                        }
                        if mask & S_PV != 0 {
                            let pv = pv.as_ref().expect("pv uniform");
                            pass.set_pipeline(&pipes.gemm_n64);
                            pass.set_bind_group(0, &fb.pv, &[]);
                            pass.dispatch_workgroups(pv.gx, pv.gy, pv.gz);
                        }
                    }
                    if mask & S_O != 0 {
                        self.k.linear(&mut pass, &b.o, seq, h, GemmEpilogue::ResidualAdd);
                    }
                    if mask & S_LN != 0 {
                        self.k.ln_rows(&mut pass, &b.ln2, seq);
                    }
                    if mask & S_FC1 != 0 {
                        self.k.linear(&mut pass, &b.fc1, seq, inter, GemmEpilogue::Gelu);
                    }
                    if mask & S_FC2 != 0 {
                        self.k.linear(&mut pass, &b.fc2, seq, h, GemmEpilogue::ResidualAdd);
                    }
                    // S_GELU and S_ADD: fused into `fc1`/`o`/`fc2` above.
                    let _ = (S_GELU, S_ADD);
                }
                if mask & S_LN != 0 {
                    self.k.ln_rows(&mut pass, &self.shared_bg.final_ln, seq);
                }
            }
            self.k.submit(enc);
        }
        let _ = self.k.gpu().device.poll(wgpu::PollType::wait_indefinitely());
        t.elapsed().as_secs_f64() * 1e3
    }
}
