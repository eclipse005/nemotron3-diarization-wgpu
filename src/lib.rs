//! NVIDIA Nemotron 3 Diarization on wgpu — a bit-accurate Rust port.
//!
//! This crate reproduces the official HuggingFace `transformers` implementation
//! (`nvidia/Nemotron-3-Diarization`) so it can run on any wgpu backend without
//! PyTorch or CUDA. The reference it is checked against lives one directory up:
//! the Python baseline in `../baseline/`.
//!
//! The port is **validated stage by stage against that baseline**, not written
//! top-down and hoped for. Each stage has a target file it must reproduce:
//!
//! | stage | target | checker |
//! |---|---|---|
//! | front-end (preemphasis, STFT, slaney mel, log) | `baseline/frontend/*.npz` | `front_end_check` |
//! | encoder blocks | `baseline/hidden/*__layer*.npy` | `encoder_check` |
//! | head + streaming state | `baseline/frames/*.npy` | `frame_check` |
//! | diarization output | `baseline/segments/*.json` | `diarize --check` |
//!
//! # Layout
//!
//! * [`mel`] — the audio front-end. Ported first because every later stage consumes
//!   its output, and because it is where three easy-to-miss conventions live.
//! * [`audio`] — `.wav` / `.npy` waveform reading for the binaries.
//! * [`config`] — `config.json` / `processor_config.json` and the streaming chunk
//!   geometry derived from them.
//! * [`schedule`] — the chunk-window schedule shared by offline and streaming runs.
//! * [`weights`] — `model.safetensors` loading.
//! * [`gpu`] — the wgpu backend: `device` (device/queue + staging), `kernels`
//!   (pipelines + dispatch), `gemm_wgsl` (GEMM shader template + tile picking),
//!   `shaders/*.wgsl` (fixed shaders) and `bench` (kernel-level probes).
//! * [`error`] — the crate's error type.
//!
//! The remaining modules are engine internals. They are public because the probe
//! binaries in `src/bin/` are separate crates that drive them directly, matching
//! the layout used by the sibling `qwen3-asr-wgpu` project.

mod audio;
mod config;
mod encoder;
mod error;
mod gpu;
mod head;
mod mel;
mod model;
mod npy;
mod schedule;
mod segments;
mod streaming;
mod tensor;
mod weights;

pub use audio::read_audio;
pub use config::{
    load_configs, AudioConfig, FeatureExtractorConfig, HeadConfig, ModelConfig, ModeParams,
    ProcessorConfig, StreamingConfig, StreamingMode,
};
pub use error::{DiarizationError, Result};
pub use mel::{
    frame_count, log_mel, mel_filters, slaney_mel_filterbank, Padding, LOG_ZERO_GUARD_VALUE,
};
pub use encoder::Tower;
pub use gpu::{
    api_rank, attn_sm_rows_per_wg, attn_sm_wgsl, classify_subgroup_mode, device_class_rank,
    effective_max_binding_for, flash_attn_grid, flash_attn_wgsl, gemm_shared_bytes,
    linear_gemm_wgsl, linear_prefers_narrow, list_devices, ln_wgsl, pick_linear_tile,
    select_flash_attn, select_linear_tiles, select_linear_tiles_for, select_strided_gemm_config,
    AttnShape, DeviceSelector, FlashAttnCfg, FlashAttnOverride, FlashAttnPlan, GemmEpilogue,
    GemmTile, GemmTiles, Gpu, Kernels, LinearGemmConfig, SubgroupMode, FLASH_32X16_BYTES,
    FLASH_64X16_BYTES, FLASH_64X32_BYTES, FLASH_HEAD_DIM, GEMM_128X64_K32_BYTES,
    GEMM_128X64_K32_F16_BYTES, GEMM_64X64_K16_BYTES, GEMM_64X64_K16_F16_BYTES,
    GEMM_64X64_K32_BYTES, GEMM_64X64_K32_F16_BYTES, LN_FAST_COLS,
};
pub use gpu::GpuEngine;
pub use gpu::{
    S_ADD, S_ALL, S_ATTN, S_FC1, S_FC2, S_GELU, S_LN, S_O, S_PV, S_QK, S_QKV,
    S_ROPE, S_SM,
};
pub use head::{Head, HeadTrace};
pub use model::{Chunk, ChunkTrace, Model, RunOutput};
pub use npy::{read_f32, read_f32_bytes, Array};
pub use segments::{activity_stats, extract_speaker_dict, frame_duration, Segment};
pub use streaming::{CacheConfig, CompressTrace, SpeakerCache};
pub use weights::Weights;
