//! End-to-end RTFx benchmark over a set of 16 kHz wav files.
//!
//! This is the harness every RTFx claim in this repo should come from: one
//! process, one warmup run per mode (first-run shader/pipeline compilation and
//! adapter init must not land in a timed run), N timed repetitions per file and
//! mode, median reported. Timing mirrors `diarize`: only the model forward is
//! timed (`rtfx = audio_duration / forward_s`), not model load or mel decode —
//! see `RunOutput` consumers in `diarize`.
//!
//! ```text
//! cargo run --release --bin bench_rtfx -- <dir-or-wav...> [--model DIR] \
//!     [--modes offline,low_latency,...|all] [--filter SUBSTR] [--reps N] \
//!     [--cpu] [--json OUT]
//! ```

use std::path::{Path, PathBuf};
use std::time::Instant;

use nemotron3_diarization_wgpu::{list_devices, read_audio, DeviceSelector, Model, StreamingMode};

const MODES: [(&str, StreamingMode); 4] = [
    ("offline", StreamingMode::Offline),
    ("low_latency", StreamingMode::LowLatency),
    ("very_low_latency", StreamingMode::VeryLowLatency),
    ("ultra_low_latency", StreamingMode::UltraLowLatency),
];

struct Bench {
    file: String,
    mode: String,
    duration_s: f64,
    /// Median forward time over the timed repetitions.
    forward_s: f64,
    rtfx: f64,
    num_frames: usize,
    num_chunks: usize,
}

fn main() -> anyhow::Result<()> {
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut model_dir = default_model_dir();
    let mut modes: Vec<String> = vec!["offline".to_string()];
    let mut filter = String::new();
    let mut reps = 3usize;
    let mut cpu = false;
    let mut device: Option<String> = None;
    let mut want_devices = false;
    let mut json: Option<PathBuf> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = PathBuf::from(args.get(i).ok_or_else(|| anyhow::anyhow!("--model needs a value"))?);
            }
            "--modes" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| anyhow::anyhow!("--modes needs a value"))?;
                modes = if v == "all" {
                    MODES.iter().map(|(n, _)| n.to_string()).collect()
                } else {
                    v.split(',').map(|s| s.trim().to_string()).collect()
                };
            }
            "--filter" => {
                i += 1;
                filter = args.get(i).ok_or_else(|| anyhow::anyhow!("--filter needs a value"))?.clone();
            }
            "--reps" => {
                i += 1;
                reps = args.get(i).ok_or_else(|| anyhow::anyhow!("--reps needs a value"))?.parse()?;
            }
            "--cpu" => cpu = true,
            "--device" => {
                i += 1;
                device = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("--device needs a value"))?
                        .clone(),
                );
            }
            "--list-devices" => want_devices = true,
            "--json" => {
                i += 1;
                json = Some(PathBuf::from(args.get(i).ok_or_else(|| anyhow::anyhow!("--json needs a value"))?));
            }
            "-h" | "--help" => {
                println!("usage: bench_rtfx <dir-or-wav...> [--model DIR] [--modes offline,...|all] [--filter SUBSTR] [--reps N] [--cpu | --device SPEC] [--json OUT]");
                println!("       --device auto|cpu|gpu|vulkan[:N]|metal[:N]|dx12[:N]|gl[:N]|#N|NAME");
                println!("       --list-devices  print the adapter list --device #N indexes into");
                return Ok(());
            }
            other if other.starts_with("--") => anyhow::bail!("unknown flag {other}"),
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }
    if want_devices {
        for (i, d) in list_devices()?.iter().enumerate() {
            println!(
                "{i:<3} {:<32} {:<8} {:<14} {}",
                d.name,
                d.backend,
                format!("{:?}", d.device_type),
                d.driver
            );
        }
        return Ok(());
    }
    if inputs.is_empty() {
        anyhow::bail!("no input files or directories given (try --help)");
    }
    // `--device` wins; `--cpu` keeps its historical meaning; the default is the GPU.
    let selector = match (&device, cpu) {
        (Some(spec), _) => DeviceSelector::parse(spec)?,
        (None, true) => DeviceSelector::Cpu,
        (None, false) => DeviceSelector::Gpu,
    };

    // dirs expand to their top-level *.wav, then the substring filter applies
    let mut files: Vec<PathBuf> = Vec::new();
    for p in &inputs {
        if p.is_dir() {
            let mut wavs: Vec<PathBuf> = std::fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "wav"))
                .collect();
            wavs.sort();
            files.extend(wavs);
        } else {
            files.push(p.clone());
        }
    }
    files.retain(|p| p.display().to_string().contains(&filter));
    anyhow::ensure!(!files.is_empty(), "no wav files matched the inputs/filter");

    // Model load happens once, outside every timed region.
    let model = Model::load_with_device(&model_dir, &selector)?;
    let is_cpu = model.gpu_describe().is_none();
    if let Some(d) = model.gpu_describe() {
        eprintln!("gpu: {d}");
    }
    eprintln!(
        "{} file(s), modes [{}], {reps} reps, {}",
        files.len(),
        modes.join(","),
        if is_cpu { "cpu" } else { "gpu" }
    );

    let mut results: Vec<Bench> = Vec::new();
    for mode in &modes {
        let sm = MODES
            .iter()
            .find(|(n, _)| n == mode)
            .map(|(_, m)| *m)
            .ok_or_else(|| anyhow::anyhow!("unknown mode {mode}"))?;
        // Warmup on the shortest file: first dispatch of each pipeline compiles
        // driver-level state that must not land in a timed run.
        if let Some(warm) = files.iter().min_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)) {
            run_once(&model, warm, sm)?;
        }
        for f in &files {
            let samples = read_audio(f)?;
            let duration_s = samples.len() as f64 / 16_000.0;
            let mut forwards: Vec<f64> = Vec::with_capacity(reps);
            let (mut num_frames, mut num_chunks) = (0usize, 0usize);
            for _ in 0..reps {
                let t = Instant::now();
                let out = match sm {
                    StreamingMode::Offline => model.run_offline(&samples)?,
                    _ => model.run_streaming(&samples, sm)?,
                };
                forwards.push(t.elapsed().as_secs_f64());
                num_frames = out.num_frames;
                num_chunks = out.num_chunks;
            }
            forwards.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let forward_s = forwards[forwards.len() / 2];
            results.push(Bench {
                file: f.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
                mode: mode.clone(),
                duration_s,
                forward_s,
                rtfx: duration_s / forward_s,
                num_frames,
                num_chunks,
            });
        }
    }

    let wfile = results.iter().map(|r| r.file.len()).max().unwrap_or(4).max(4);
    let wmode = results.iter().map(|r| r.mode.len()).max().unwrap_or(5).max(5);
    println!(
        "{:<w$} {:<wm$} {:>10} {:>10} {:>8} {:>6} {:>6}",
        "file", "mode", "audio_s", "forward_s", "rtfx", "frames", "chunks",
        w = wfile,
        wm = wmode
    );
    for r in &results {
        println!(
            "{:<w$} {:<wm$} {:>10.2} {:>10.3} {:>8.1} {:>6} {:>6}",
            r.file, r.mode, r.duration_s, r.forward_s, r.rtfx, r.num_frames, r.num_chunks,
            w = wfile,
            wm = wmode
        );
    }

    if let Some(p) = json {
        let doc = serde_json::json!({
            "gpu": model.gpu_describe(),
            "cpu": is_cpu,
            "reps": reps,
            "results": results.iter().map(|r| serde_json::json!({
                "file": r.file, "mode": r.mode, "duration_s": r.duration_s,
                "forward_s": r.forward_s, "rtfx": r.rtfx,
                "num_frames": r.num_frames, "num_chunks": r.num_chunks,
            })).collect::<Vec<_>>(),
        });
        std::fs::write(&p, serde_json::to_string_pretty(&doc)? + "\n")?;
        eprintln!("wrote {p:?}");
    }
    Ok(())
}

fn run_once(model: &Model, path: &Path, mode: StreamingMode) -> anyhow::Result<()> {
    let samples = read_audio(path)?;
    match mode {
        StreamingMode::Offline => model.run_offline(&samples)?,
        _ => model.run_streaming(&samples, mode)?,
    };
    Ok(())
}

/// Same lookup order as `diarize`: an in-tree `models/` first, then a sibling
/// reference checkout, then a sibling `models/`.
fn default_model_dir() -> PathBuf {
    const NAME: &str = "Nemotron-3-Diarization";
    let candidates = [
        PathBuf::from("models").join(NAME),
        PathBuf::from("../nemotron3-diarization/models").join(NAME),
        PathBuf::from("../models").join(NAME),
    ];
    for cand in &candidates {
        if cand.join("model.safetensors").exists() {
            return cand.clone();
        }
    }
    candidates[0].clone()
}
