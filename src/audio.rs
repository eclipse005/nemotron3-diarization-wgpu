//! Waveform input for the binaries: `.wav` (16-bit PCM or float32, any channel
//! count) and the Python baseline's `.npy` f32 dumps, both returned as mono f32
//! at whatever rate the file carries — the caller owns the 16 kHz contract.

use std::path::Path;

use crate::error::{DiarizationError, Result};
use crate::npy::read_f32;

/// 16 kHz mono in, `Vec<f32>` out. `.npy` is the baseline's own waveform dump; `.wav`
/// is read with `hound` and downmixed to mono.
pub fn read_audio(path: &Path) -> Result<Vec<f32>> {
    if path.extension().is_some_and(|e| e == "npy") {
        return Ok(read_f32(path)?.data.into_iter().map(|v| v as f32).collect());
    }
    let wav_err = |e: hound::Error| {
        DiarizationError::UnsupportedAudio(format!("{}: {e}", path.display()))
    };
    let mut reader = hound::WavReader::open(path).map_err(wav_err)?;
    let spec = reader.spec();
    if spec.channels < 1 {
        return Err(DiarizationError::UnsupportedAudio(format!(
            "{} has no channels",
            path.display()
        )));
    }
    if spec.sample_format != hound::SampleFormat::Float && spec.bits_per_sample != 16 {
        return Err(DiarizationError::UnsupportedAudio(format!(
            "{} must be 16-bit PCM or float32",
            path.display()
        )));
    }
    let ch = spec.channels as usize;
    let float = spec.sample_format == hound::SampleFormat::Float;
    // hound only lets you read samples in the encoding the file actually uses, so
    // 16-bit PCM has to be read as `i16` and scaled here. Reading it as `f32` is the
    // single most common wav format and used to fail with "The sample format differs
    // from the destination format".
    let mut out = Vec::new();
    if float {
        for s in reader.samples::<f32>() {
            out.push(s.map_err(wav_err)?);
        }
    } else {
        for s in reader.samples::<i16>() {
            out.push(s.map_err(wav_err)? as f32 / 32768.0);
        }
    }
    if out.len() % ch != 0 {
        return Err(DiarizationError::UnsupportedAudio(format!(
            "{} is not a whole number of frames",
            path.display()
        )));
    }
    if ch == 1 {
        return Ok(out);
    }
    Ok(out.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect())
}
