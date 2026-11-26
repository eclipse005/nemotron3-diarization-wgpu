//! Stage-5 validation: do the wgpu kernels reproduce the CPU encoder and head?
//!
//! 1. Print the adapter.
//! 2. Run the GPU tower on the first offline window of `diarization_example`
//!    and diff against the CPU tower (and against `baseline/hidden/...final_ln.npy`).
//! 3. Run the GPU head on the reference hidden states and diff against the CPU head.
//!
//! Usage:  cargo run --release --bin gpu_check [../baseline] [file-stem] [ckpt]
//!
//! `LOGITS_4MODE_CHECK=1` replaces the whole flow: it treats argument 1 as an audio
//! file (`.wav` or `.npy`) and compares CPU and GPU **raw logits end to end** in all
//! four modes.

use std::path::PathBuf;
use std::time::Instant;

use nemotron3_diarization_wgpu::{
    read_audio, read_f32, DeviceSelector, GemmEpilogue, GpuEngine, Model, StreamingMode, Weights,
};

fn maxdiff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .fold(0.0, f64::max)
}

/// `maxdiff`, `rms` and the number of sign flips at the 0.5 decision boundary.
fn logits_stats(got: &[f32], want: &[f32], ns: usize) -> (f64, f64, usize) {
    let n = got.len().min(want.len()) / ns * ns;
    let (mut worst, mut sum_sq, mut flips) = (0.0f64, 0.0f64, 0usize);
    for i in 0..n {
        let g = got[i] as f64;
        let w = want[i] as f64;
        let d = (g - w).abs();
        sum_sq += d * d;
        worst = worst.max(d);
        let sg = 1.0 / (1.0 + (-g).exp());
        let sw = 1.0 / (1.0 + (-w).exp());
        if (sg > 0.5) != (sw > 0.5) {
            flips += 1;
        }
    }
    let rms = if n == 0 { 0.0 } else { (sum_sq / n as f64).sqrt() };
    (worst, rms, flips)
}

fn main() -> anyhow::Result<()> {
    let root = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "../baseline".into()));
    let stem = std::env::args().nth(2).unwrap_or_else(|| "diarization_example".into());
    let ckpt = PathBuf::from(
        std::env::args().nth(3).unwrap_or_else(|| "../models/Nemotron-3-Diarization".into()),
    );

    // `NEMOTRON_DEVICE` picks the adapter (e.g. `vulkan`, `vulkan:0`, `#1`, a name).
    // The default is the best GPU; DX12 is avoided because it hangs on this machine.
    let selector = match std::env::var("NEMOTRON_DEVICE") {
        Ok(v) => DeviceSelector::parse(&v)?,
        Err(_) => DeviceSelector::Gpu,
    };

    if std::env::var("LOGITS_4MODE_CHECK").is_ok() {
        // Argument 1 is an audio file here, not the baseline directory.
        let samples = read_audio(&root)?;
        println!(
            "audio {}: {} samples ({:.2} s)",
            root.display(),
            samples.len(),
            samples.len() as f64 / 16_000.0
        );
        let cpu = Model::load(&ckpt)?;
        let gpu = Model::load_with_device(&ckpt, &selector)?;
        if let Some(d) = gpu.gpu_describe() {
            println!("  {d}");
        }
        let ns = cpu.num_speakers();
        let mut failed = Vec::new();
        println!("\nmode                frames   maxdiff      rms   flips/total   verdict");
        for (name, mode) in [
            ("offline", StreamingMode::Offline),
            ("low_latency", StreamingMode::LowLatency),
            ("very_low_latency", StreamingMode::VeryLowLatency),
            ("ultra_low_latency", StreamingMode::UltraLowLatency),
        ] {
            let t = Instant::now();
            let c = match mode {
                StreamingMode::Offline => cpu.run_offline(&samples)?,
                other => cpu.run_streaming(&samples, other)?,
            };
            let cpu_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let g = match mode {
                StreamingMode::Offline => gpu.run_offline(&samples)?,
                other => gpu.run_streaming(&samples, other)?,
            };
            let gpu_s = t.elapsed().as_secs_f64();
            let n = c.num_frames.min(g.num_frames);
            let (worst, rms, flips) = logits_stats(
                &g.logits[..n * ns],
                &c.logits[..n * ns],
                ns,
            );
            let ok = worst < 2e-2 && flips == 0;
            if !ok {
                failed.push(name);
            }
            println!(
                "{name:<18} {n:>6} {worst:>9.3e} {rms:>8.3e} {:>6}/{:<6} {:>9}   cpu {cpu_s:5.2}s gpu {gpu_s:5.2}s",
                flips,
                n * ns,
                if ok { "ok" } else { "FAIL" }
            );
            if c.num_frames != g.num_frames {
                eprintln!(
                    "  {}: frame count differs, cpu {} gpu {}",
                    name, c.num_frames, g.num_frames
                );
            }
        }
        if failed.is_empty() {
            println!("\nall four modes: raw logits match the CPU path (maxdiff < 2e-2, flips 0).");
            return Ok(());
        }
        eprintln!("\nfailed modes: {}", failed.join(", "));
        std::process::exit(1);
    }

    let w = Weights::load(&ckpt)?;
    let cpu = Model::load(&ckpt)?;
    let mut gpu = GpuEngine::load_with_device(&cpu.cfg, &w, &selector)?;
    println!("gpu: {}", gpu.describe());
    if std::env::var("EMBED_CHECK").is_ok() {
        // offline embeds one window at a time instead of the whole recording (that
        // is what removed the ~10.9 min length cap), so the per-window path has to
        // be bit-identical to the whole-file one. Windows overlap by the right
        // context, which is why several of these are not aligned to the window size.
        for (frames, win) in [(2049usize, 380usize), (4001, 380), (9761, 380), (20011, 380), (9761, 341), (9761, 1024)] {
            let (worst, exact) = gpu.check_embed_range(frames, win);
            println!(
                "  embed {frames:6} frames, window {win:5}: maxdiff {worst:.3e}  {}",
                if exact { "bit-identical" } else { "FAIL" }
            );
        }
        return Ok(());
    }
    if std::env::var("CONCUR_CHECK").is_ok() {
        for seq in [24u32, 128, 380] {
            let (solo, pair, chain) = gpu.probe_dispatch_concurrency(seq);
            println!(
                "  seq={seq:4}  solo {solo:7.3} ms | pair(disjoint) {pair:7.3} ms ({:.2}x solo) | chain(dependent) {chain:7.3} ms ({:.2}x solo)",
                pair / solo, chain / solo
            );
        }
        return Ok(());
    }
    if std::env::var("ATTN_CHAIN_CHECK").is_ok() {
        for seq in [64u32, 380] {
            let d = gpu.check_attn_chain(seq, &w);
            println!("  attn-chain seq={seq}: maxdiff {d:.3e}  {}", if d < 1e-3 { "ok" } else { "FAIL" });
        }
        return Ok(());
    }
    if std::env::var("QKV_CHECK").is_ok() {
        for seq in [17u32, 64, 380] {
            let d = gpu.check_qkv(seq, &w);
            println!("  qkv seq={seq}: maxdiff {d:.3e}  {}", if d < 1e-3 { "ok" } else { "FAIL" });
        }
        return Ok(());
    }
    if std::env::var("ROPE_CHECK").is_ok() {
        for seq in [380u32, 505, 684, 1024] {
            let (d, unwritten) = gpu.check_rope(seq);
            println!("  rope seq={seq}: maxdiff {d:.3e} unwritten {unwritten:.0}  {}", if d < 1e-5 { "ok" } else { "FAIL" });
        }
        return Ok(());
    }
    if std::env::var("ATTN_GEMM_CHECK").is_ok() {
        // The two attention GEMMs are separate strided instantiations with their
        // own operand/result strides; GEMM_CHECK never touches them.
        let h = cpu.cfg.audio_config.hidden_size as u32;
        let nh = cpu.cfg.audio_config.num_attention_heads as u32;
        let hd = h / nh;
        for seq in [8u32, 17, 64, 130, 380, 684] {
            let dq = gpu.check_gemm_qk(seq, nh, hd, h);
            let dp = gpu.check_gemm_pv(seq, nh, hd, h);
            println!(
                "  attn-gemm seq={seq}: qk maxdiff {dq:.3e} {}  pv maxdiff {dp:.3e} {}",
                if dq < 1e-3 { "ok" } else { "FAIL" },
                if dp < 1e-3 { "ok" } else { "FAIL" }
            );
        }
        return Ok(());
    }
    if std::env::var("SM_CHECK").is_ok() {
        // `subgroup_mode` is what `attn_sm` was generated for; `valid == 0` covers
        // the fully masked row, which used to divide by zero.
        println!("  attn_sm generated for {:?} ({} rows/workgroup)", gpu.subgroup_mode(), gpu.attn_sm_rows());
        for (rows, cols, valid) in [(3040u32, 380u32, 380u32), (5472, 684, 684), (5472, 684, 683), (17, 64, 40), (8, 8, 5), (16, 512, 512), (16, 512, 0)] {
            let d = gpu.check_attn_softmax(rows, cols, valid);
            println!(
                "  softmax {rows}x{cols} valid={valid}: maxdiff {d:.3e}  {}",
                if d < 1e-5 { "ok" } else { "FAIL" }
            );
        }
        return Ok(());
    }
    if std::env::var("GEMM_CHECK").is_ok() {
        // `GEMM_SHAPE=m,n,k` narrows this to one case, which is how a kernel
        // edit gets bisected down to a single tile/k combination.
        // The `n` values deliberately include a narrow one (8, the head's
        // `out_proj`): a column-mapping bug that only shows up off the tile
        // boundary passes every full-tile shape.
        let mut shapes: Vec<(u32, u32, u32)> = vec![
            (128, 128, 512),
            (380, 512, 512),
            (380, 2048, 512),
            (684, 512, 512),
            (505, 512, 512),
            (380, 100, 512),
            (380, 8, 512),
            (17, 24, 512),
            (380, 192, 512),
            (380, 8, 192),
        ];
        if let Ok(v) = std::env::var("GEMM_SHAPE") {
            let p: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            assert_eq!(p.len(), 3, "GEMM_SHAPE wants m,n,k");
            shapes = vec![(p[0], p[1], p[2])];
        }
        println!(
            "  tiles {:?} | forced tile {:?}",
            gpu.linear_tiles(),
            std::env::var("NEMOTRON_GEMM_TILE").ok()
        );
        for (m, n, k) in shapes {
            let d = gpu.check_gemm(m, n, k);
            println!(
                "  gemm {m}x{n}x{k} [{}]: maxdiff {d:.3e}  {}",
                gpu.linear_tile_of(m, n).label(),
                if d < 1e-3 { "ok" } else { "FAIL" }
            );
        }
        return Ok(());
    }
    if std::env::var("GEMM_EPI_CHECK").is_ok() {
        // Every tile x every epilogue, on the shapes the model actually launches plus
        // the narrow `out_proj` and the small head projections. `check_gemm_tile`
        // forces the tier, so this is the check the unit tests cannot do on a device
        // that does not compile all three.
        let tiles = gpu.linear_tiles().to_vec();
        let shapes: [(u32, u32, u32); 5] = [
            (128, 512, 512),
            (380, 192, 512),
            (380, 8, 192),
            (17, 24, 512),
            (505, 512, 512),
        ];
        let mut worst_all = 0.0f64;
        for tile in tiles {
            for ep in GemmEpilogue::ALL {
                let mut worst = 0.0f64;
                for (m, n, k) in shapes {
                    worst = worst.max(gpu.check_gemm_tile(m, n, k, ep, Some(tile)));
                }
                worst_all = worst_all.max(worst);
                println!(
                    "  gemm {} / {:<12} maxdiff {worst:.3e}  {}",
                    tile.label(),
                    ep.label(),
                    if worst < 1e-3 { "ok" } else { "FAIL" }
                );
            }
        }
        println!("  worst {}", if worst_all < 1e-3 { "ok" } else { "FAIL" });
        return Ok(());
    }
    if std::env::var("GEMM_BENCH").is_ok() {
        // Tier A/B: run this with `NEMOTRON_GEMM_TILE=auto`, `128x64` and `64x64` and
        // diff the lines. `n` is the layer's output width, so 512 is `o`/`fc2`,
        // 1536 the packed `qkv` and 2048 `fc1` -- the three shapes the tower runs.
        use nemotron3_diarization_wgpu::GemmEpilogue as E;
        gpu.warm_gpu();
        let seqs: Vec<u32> = std::env::var("GEMM_SEQ")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![64, 128, 256, 380, 505, 684]);
        println!("tile(seq,n)                 ms      TFLOP/s");
        for (n, ep) in [(512u32, E::ResidualAdd), (1536, E::Plain), (2048, E::Gelu)] {
            for seq in &seqs {
                let seq = *seq;
                let _ = gpu.bench_gemm(seq, n, ep, 5);
                let (ms, tflops) = gpu.bench_gemm(seq, n, ep, 40);
                println!(
                    "  {:<10} {seq:>4} n={n:<5} {ms:>7.1} {tflops:>8.2}",
                    gpu.linear_tile_of(seq, n).label()
                );
            }
        }
        return Ok(());
    }
    if std::env::var("SUBMIT_COST").is_ok() {
        gpu.warm_gpu();
        println!("what                         per-submit ms");
        for (name, ms) in gpu.probe_submit_cost() {
            println!("{name:<28} {ms:8.3}");
        }
        return Ok(());
    }
    if std::env::var("TOWER_CURVE").is_ok() {
        // Where does a tower's time actually go, as a function of seq? The
        // streaming modes walk seq from 4/8/13 up to ~541, and every number
        // measured in Stage 1 was at seq 380-684, i.e. only the fat end. This
        // prints full-tower time next to linear-GEMM-only time and attention
        // time so the non-GEMM residue (softmax, layer norms, per-dispatch
        // overhead, and the idle SMs when gy*gx < 6) is visible directly.
        use nemotron3_diarization_wgpu::{S_ADD, S_ALL, S_ATTN, S_FC1, S_FC2, S_GELU, S_LN, S_O, S_QKV, S_ROPE, S_SM};
        let seqs: Vec<u32> = std::env::var("STAGE_SEQ")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![4, 8, 13, 24, 40, 64, 96, 128, 192, 256, 320, 380, 464, 541, 684]);
        let iters: u32 = std::env::var("STAGE_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
        let lin = S_QKV | S_O | S_FC1 | S_FC2;
        gpu.warm_gpu();
        println!("seq    tower    linear   attn   other   lin TFLOP/s  whole-tower TFLOP/s   ms/dispatch");
        for seq in seqs {
            let _ = gpu.bench_stages(seq, seq, S_ALL, 5);
            let full = gpu.bench_stages(seq, seq, S_ALL, iters) / iters as f64;
            let lin_t = gpu.bench_stages(seq, seq, lin, iters) / iters as f64;
            let attn_t = gpu.bench_stages(seq, seq, S_ATTN, iters) / iters as f64;
            let other = (full - lin_t - attn_t).max(0.0);
            // 2 layers-worth of the four linear GEMMs, per tower
            let flop = 2.0 * seq as f64 * (1536.0 * 512.0 + 512.0 * 512.0 + 2048.0 * 512.0 + 512.0 * 2048.0) * 31.0;
            let per_tower = full * 1000.0; // ms
            // 10 dispatches per layer x 31 layers, plus the two shared layer norms.
            let dispatches = 31.0 * 10.0 + 2.0;
            println!(
                "{seq:<5} {full:7.3}ms {lin_t:7.3}ms {attn_t:6.3}ms {other:6.3}ms {:>9.3} {:>17.3} {:>13.4}",
                flop / (lin_t * 1e9),
                flop / (full * 1e9),
                per_tower / dispatches
            );
        }
        let _ = (S_LN, S_GELU, S_ADD, S_ROPE, S_SM);
        return Ok(());
    }
    if std::env::var("ATTN_BENCH").is_ok() {
        use nemotron3_diarization_wgpu::{
            S_ADD, S_ALL, S_ATTN, S_FC1, S_FC2, S_GELU, S_LN, S_O, S_PV, S_QK, S_QKV, S_ROPE, S_SM,
        };
        let iters: u32 = std::env::var("STAGE_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20);
        // Default is the fat end, but the streaming modes actually run at the seq
        // values round 18 found to matter most -- 385..512 is 36% of
        // `ultra_low_latency`'s steps -- so `ATTN_SEQ=392,512` measures where the
        // work is.
        let attn_seqs: Vec<u32> = std::env::var("ATTN_SEQ")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![380, 505, 684]);
        println!("gemm tiles {:?} | ln/attn_sm {:?}", gpu.linear_tiles(), gpu.subgroup_mode());
        let flash = gpu.uses_flash_attn();
        println!("attention path: {}", gpu.attn_desc());
        for seq in attn_seqs {
            println!("\nattention, seq {seq}, {iters} layers each");
            if flash {
                // FlashAttention-2 is one dispatch per layer, so it is timed on its own
                // rather than as the qk+softmax+pv chain: `S_ATTN` is exactly that one
                // dispatch, 31 times per tower.
                let _ = gpu.bench_stages(seq, seq, S_ATTN, 2);
                let t = gpu.bench_stages(seq, seq, S_ATTN, iters);
                let fl = 2.0 * 2.0 * seq as f64 * seq as f64 * 8.0 * 64.0 * 31.0 * iters as f64;
                println!(
                    "  {:<10} {t:>8.1} ms  ({:>6.1} us/tower, {:>5.1} us/layer)  \
                     {:.1} GFLOP -> {:.3} TFLOP/s",
                    "flash_attn",
                    t / iters as f64 * 1e3,
                    t / iters as f64 / 31.0 * 1e3,
                    fl / 1e9,
                    fl / (t * 1e9)
                );
            } else {
                for (name, bit) in [("qk gemm", S_QK), ("softmax", S_SM), ("pv gemm", S_PV)] {
                    let _ = gpu.bench_stages(seq, seq, bit, 2);
                    let t = gpu.bench_stages(seq, seq, bit, iters);
                    println!(
                        "  {name:<10} {t:>8.1} ms  ({:>6.1} us/tower, {:>5.1} us/layer)",
                        t / iters as f64 * 1e3,
                        t / iters as f64 / 31.0 * 1e3
                    );
                }
            }
            let _ = gpu.bench_stages(seq, seq, S_ALL, 2);
            let full = gpu.bench_stages(seq, seq, S_ALL, iters);
            let no_attn = gpu.bench_stages(seq, seq, S_ALL & !S_ATTN, iters);
            let attn = full - no_attn;
            // `attn` is `full - no_attn`, and both are totals over `iters` *towers*,
            // each of which runs all 31 layers -- so the flop count needs the x31.
            // Without it the printed figure is 31x too low, which is the same class
            // of error as round 9's un-divided tower total.
            let fl = 2.0 * 2.0 * seq as f64 * seq as f64 * 8.0 * 64.0 * 31.0 * iters as f64;
            println!(
                "  {:<10} {attn:>8.1} ms  ({:.1} us/tower)  {:.1} GFLOP -> {:.3} TFLOP/s",
                if flash { "attn (in tower)" } else { "attention" },
                attn / iters as f64 * 1e3,
                fl / 1e9,
                fl / (attn * 1e9)
            );
            println!("  {:<10} {:>8.1} ms", "no attn", no_attn);
            for (name, bit) in [
                ("qkv gemm", S_QKV),
                ("o gemm", S_O),
                ("fc1 gemm", S_FC1),
                ("fc2 gemm", S_FC2),
                ("layer_norm", S_LN),
                ("rope_qk", S_ROPE),
                ("gelu", S_GELU),
                ("add", S_ADD),
            ] {
                let t = gpu.bench_stages(seq, seq, bit, iters);
                println!("  {name:<10} {t:>8.1} ms");
            }
        }
        return Ok(());
    }
    if std::env::var("STAGE_BENCH").is_ok() {
        use nemotron3_diarization_wgpu::{S_ALL, S_ATTN, S_ADD, S_FC1, S_FC2, S_GELU, S_LN, S_O, S_QKV, S_ROPE};
        let iters: u32 = std::env::var("STAGE_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        for seq in [380u32, 684] {
            println!("\ntower stage breakdown, seq {seq}, {iters} towers, 31 layers each");
            let _ = gpu.bench_stages(seq, seq, S_ALL, 2);
            let full = gpu.bench_stages(seq, seq, S_ALL, iters);
            println!("  {:<22} {:>9.1} ms", "everything", full);
            let mut prev = full;
            for (name, bit) in [
                ("attn", S_ATTN),
                ("qkv gemm", S_QKV),
                ("o gemm", S_O),
                ("fc1 gemm (gelu)", S_FC1),
                ("fc2 gemm", S_FC2),
                ("layer_norm", S_LN),
                ("rope_qk", S_ROPE),
                ("gelu (fused)", S_GELU),
                ("residual add (fused)", S_ADD),
            ] {
                let t = gpu.bench_stages(seq, seq, S_ALL & !bit, iters);
                println!(
                    "  {:<22} {:>9.1} ms   (without it: {:>8.1} ms, cost {:>7.1} ms)",
                    name,
                    t,
                    t,
                    prev - t
                );
                prev = t;
            }
            // attention arithmetic, for a TFLOP/s read
            let nh = 8.0f64;
            let hd = 64.0f64;
            let fl = 2.0 * 2.0 * seq as f64 * seq as f64 * nh * hd * 31.0 * iters as f64;
            let t_attn = full - gpu.bench_stages(seq, seq, S_ALL & !S_ATTN, iters);
            println!("  attention = {fl:.1} MFLOP -> {:.3} TFLOP/s", fl / (t_attn * 1e9));
        }
        return Ok(());
    }

    let samples: Vec<f32> = read_f32(&root.join("waveforms").join(format!("{stem}.npy")))?
        .data
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let fe = &cpu.proc.feature_extractor;

    let t0 = Instant::now();
    let mut trace = Vec::new();
    cpu.run_offline_capturing(&samples, Some(&mut trace))?;
    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
    let w0 = &trace[0];
    println!(
        "cpu first window: {} frames, valid {}, scored {}, {cpu_ms:.0} ms for the whole file",
        w0.window_frames, w0.valid_frames, w0.scored_frames
    );

    let filters = nemotron3_diarization_wgpu::mel_filters(fe);
    let mut mel = nemotron3_diarization_wgpu::log_mel(
        &samples,
        fe,
        nemotron3_diarization_wgpu::Padding::Centered,
        &filters,
    );
    let valid_mel = nemotron3_diarization_wgpu::frame_count(
        samples.len(),
        fe,
        nemotron3_diarization_wgpu::Padding::Centered,
    );
    mel.resize((valid_mel + 1) * fe.feature_size, 0.0);
    let cpu_tower = cpu.tower.as_ref().expect("gpu_check loads the CPU model");
    let all_embeds = cpu_tower.embed(&mel, valid_mel + 1);
    let hidden = cpu.hidden_size();
    let win = w0.window_frames;
    let window = &all_embeds[..win * hidden];

    let t1 = Instant::now();
    let gpu_enc = gpu.forward_embeds(window, w0.valid_frames)?;
    let gpu_enc_ms = t1.elapsed().as_secs_f64() * 1e3;
    let cpu_enc = &w0.encoder_out;
    let d_enc = maxdiff(&gpu_enc, cpu_enc);
    println!(
        "encoder  GPU vs CPU  maxdiff {d_enc:.3e}  ({gpu_enc_ms:.1} ms for {} frames)",
        win
    );

    let final_ln = read_f32(&root.join("hidden").join(format!("{stem}__offline__final_ln.npy")))?;
    let d_ref = maxdiff(&gpu_enc, &final_ln.data[..win * hidden].iter().map(|v| *v as f32).collect::<Vec<_>>());
    println!("encoder  GPU vs baseline final_ln  maxdiff {d_ref:.3e}");

    let t2 = Instant::now();
    let gpu_head = gpu.head_forward(&gpu_enc, win)?;
    let gpu_head_ms = t2.elapsed().as_secs_f64() * 1e3;
    let cpu_head = cpu
        .head
        .as_ref()
        .expect("gpu_check loads the CPU model")
        .forward(&w0.encoder_out, win);
    let d_head = maxdiff(&gpu_head, &cpu_head);
    println!(
        "head     GPU vs CPU  maxdiff {d_head:.3e}  ({gpu_head_ms:.1} ms)"
    );

    println!("\nfull offline on GPU…");
    let gpu_model = Model::load_gpu(&ckpt)?;
    if let Some(d) = gpu_model.gpu_describe() {
        println!("  {d}");
    }
    let t3 = Instant::now();
    let out = gpu_model.run_offline(&samples)?;
    let gpu_off_s = t3.elapsed().as_secs_f64();
    let frames_ref = read_f32(&root.join("frames").join(format!("{stem}__offline.npy")))?;
    let (mut max_abs, mut sum_sq, mut flips) = (0.0f64, 0.0f64, 0usize);
    let ns = cpu.num_speakers();
    let n = out.num_frames.min(frames_ref.rows());
    for t in 0..n {
        for s in 0..ns {
            let got = out.logits[t * ns + s] as f64;
            let want = frames_ref.data[t * frames_ref.cols() + s];
            let d = (got - want).abs();
            sum_sq += d * d;
            max_abs = max_abs.max(d);
            let sg = 1.0 / (1.0 + (-got as f32).exp());
            let sw = 1.0 / (1.0 + (-want as f32).exp());
            if (sg > 0.5) != (sw > 0.5) {
                flips += 1;
            }
        }
    }
    let rms = (sum_sq / (n * ns) as f64).sqrt();
    println!(
        "  {n} frames in {gpu_off_s:.2}s  maxdiff {max_abs:.3e} rms {rms:.3e}  flips {flips}/{}",
        n * ns
    );

    let ok = d_enc < 2e-2 && d_head < 2e-2 && max_abs < 2e-2 && flips == 0;
    if ok {
        println!("\nwgpu encoder, head, and offline logits match the reference.");
        Ok(())
    } else {
        eprintln!("\nwgpu does NOT match (encoder {d_enc:.3e}, head {d_head:.3e}, logits {max_abs:.3e}, flips {flips})");
        std::process::exit(1);
    }
}
