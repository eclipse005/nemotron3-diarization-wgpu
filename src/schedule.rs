//! The chunk-window schedule shared by offline and streaming runs.
//!
//! Offline and streaming differ only in *where* the embeddings come from;
//! everything after that is one loop ([`crate::model::Model::step`] over
//! [`Inputs`]). The span math here is pure arithmetic over frame counts, so it
//! is testable without a model.

use crate::model::ChunkTrace;

/// What the per-chunk loop reads its encoder input from.
///
/// Offline and streaming differ only in *where* the embeddings come from: offline
/// embeds the whole file once and hands out sub-ranges, streaming embeds each chunk as
/// it arrives. Everything after that is identical.
pub enum Inputs<'a> {
    /// The offline path keeps the **mel** spectrogram, not the embeddings, and
    /// embeds one window at a time inside the loop. That is what removes the
    /// length limit: the whole-recording embedder output used to be materialised
    /// in one GPU buffer, so a long file overflowed it (and the CPU `Vec` with
    /// it). Every window is at most `chunk_length + chunk_right_context` groups,
    /// which is what the encoder scratch is sized for anyway.
    Offline {
        mel: &'a [f32],
        /// Frames handed to the embedder, `valid + 1` (see `run_offline`).
        num_mel_frames: usize,
        /// Real mel frames; the last encoder group's mask comes from this.
        valid: usize,
        /// `(start, end)` encoder-frame ranges, right-context already added.
        spans: Vec<(usize, usize)>,
        /// Scored frames of each window, which is `end - start` minus the right context.
        chunk_frames: Vec<usize>,
        /// Frames the *whole run* is truncated to, applied after concatenation.
        total_mel_frames: usize,
        capture: Option<&'a mut Vec<ChunkTrace>>,
    },
    Streaming {
        /// `(embeddings, scored encoder frames, mel frames)` per chunk.
        chunks: Vec<(Vec<f32>, usize, usize)>,
    },
    /// Diagnostic A/B twin of [`Inputs::Offline`]: the whole recording embedded up
    /// front. Needs a whole-recording buffer, so it hits the length cap; see
    /// `OFFLINE_WHOLEFILE`.
    OfflineWhole {
        embeds: &'a [f32],
        mask: &'a [bool],
        spans: Vec<(usize, usize)>,
        chunk_frames: Vec<usize>,
        total_mel_frames: usize,
        capture: Option<&'a mut Vec<ChunkTrace>>,
    },
}

/// Offline window schedule: `(start, end)` encoder-frame spans with right-context
/// already added, one per chunk, plus each window's scored-frame count.
///
/// Chunks are `chunk_length` encoder frames wide, non-overlapping, and carry
/// `chunk_right_context` extra frames that the head needs before their logits are
/// scored (the look-ahead is consumed, not emitted).
pub fn offline_spans(
    groups: usize,
    chunk_length: usize,
    chunk_right_context: usize,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut spans = Vec::new();
    let mut chunk_frames = Vec::new();
    let mut start = 0usize;
    while start < groups {
        let end = (start + chunk_length).min(groups);
        spans.push((start, (end + chunk_right_context).min(groups)));
        chunk_frames.push(end - start);
        start += chunk_length;
    }
    (spans, chunk_frames)
}

#[cfg(test)]
mod tests {
    use super::offline_spans;

    #[test]
    fn spans_cover_every_group_exactly_once() {
        // chunk_length 340, right context 40 — the model's real geometry
        let (spans, frames) = offline_spans(1000, 340, 40);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans, vec![(0, 380), (340, 720), (680, 1000)]);
        assert_eq!(frames, vec![340, 340, 320]);
        let scored: usize = frames.iter().sum();
        assert_eq!(scored, 1000); // look-ahead is not double-counted

        let (spans, frames) = offline_spans(10, 340, 40);
        assert_eq!(spans, vec![(0, 10)]);
        assert_eq!(frames, vec![10]);

        assert!(offline_spans(0, 340, 40).0.is_empty());
    }
}
