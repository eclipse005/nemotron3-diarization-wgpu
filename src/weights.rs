//! `model.safetensors` loading, zero-copy.
//!
//! The checkpoint is a flat map of 417 `F32` tensors under three top-level prefixes:
//! `model` (audio tower + head), `classifier` and `silence_embeds`.
//!
//! The file is **memory-mapped** and only the header is parsed; a tensor's bytes stay
//! in the page cache and are handed out as a slice into the mapping. The eager
//! `Vec<f32>`-per-tensor copy this replaces cost ~1.1 GiB of RSS *and* a second of
//! load time for a 400 MiB checkpoint, and the GPU path does not need the copy at
//! all: it uploads `tensor_bytes` straight to the device.
//!
//! Transposes are deliberately **not** done here. Weights keep the layout the
//! checkpoint has, and the GEMM path handles the orientation, so a diff against the
//! reference never depends on this file having reshuffled anything.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use safetensors::SafeTensors;

use crate::error::{DiarizationError, Result};

/// Where the tensor bytes live: a read-only mapping of `model.safetensors`, or a
/// caller-owned buffer ([`Weights::from_bytes`]).
enum Backing {
    Mmap(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            // `Mmap` derefs to `[u8]`.
            Backing::Mmap(m) => m,
            Backing::Owned(v) => v,
        }
    }
}

/// Header entry for one tensor. `offset`/`len` are byte positions **inside the
/// backing buffer**, so a tensor never allocates.
#[derive(Debug, Clone)]
struct TensorMeta {
    shape: Vec<usize>,
    offset: usize,
    len: usize,
}

/// All tensors from a checkpoint, keyed by their safetensors name.
pub struct Weights {
    backing: Backing,
    tensors: BTreeMap<String, TensorMeta>,
}

impl fmt::Debug for Weights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Weights")
            .field("tensors", &self.tensors.len())
            .field("bytes", &self.backing.bytes().len())
            .finish()
    }
}

impl Weights {
    /// Map `model.safetensors` from a checkpoint directory.
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let path = dir.join("model.safetensors");
        let file = std::fs::File::open(&path).map_err(|e| DiarizationError::io(&path, e))?;
        // SAFETY: the checkpoint is treated as read-only by every consumer in this
        // crate (tensor slices are returned as `&[u8]`/`&[f32]`), and the mapping is
        // owned by `Weights`, so it outlives every slice handed out.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| DiarizationError::io(&path, e))?;
        Self::from_backing(Backing::Mmap(map))
    }

    /// Parse an in-memory checkpoint. The bytes are copied once into an owned buffer
    /// (they must outlive every tensor view this returns).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_backing(Backing::Owned(bytes.to_vec()))
    }

    fn from_backing(backing: Backing) -> Result<Self> {
        let base = backing.bytes();
        let st = SafeTensors::deserialize(base)?;
        let mut tensors = BTreeMap::new();
        for name in st.names() {
            let t = st.tensor(name)?;
            if t.dtype() != safetensors::Dtype::F32 {
                return Err(DiarizationError::TensorDtype {
                    name: name.to_string(),
                    dtype: format!("{:?}", t.dtype()),
                });
            }
            let shape: Vec<usize> = t.shape().to_vec();
            let data = t.data();
            let len = shape.iter().product::<usize>() * 4;
            if data.len() != len {
                return Err(DiarizationError::TensorShape {
                    name: name.to_string(),
                    got: shape,
                    expected: vec![len / 4],
                });
            }
            // The view borrows `base`, so the distance from the start of the mapping
            // is the byte offset to hand out later.
            let offset = data.as_ptr() as usize - base.as_ptr() as usize;
            tensors.insert(name.to_string(), TensorMeta { shape, offset, len });
        }
        Ok(Self { backing, tensors })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    fn meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    fn check<'a>(&'a self, name: &str, expected: &[usize]) -> Result<(&'a TensorMeta, &'a [u8])> {
        let meta = self.meta(name).ok_or_else(|| DiarizationError::MissingTensor {
            name: name.to_string(),
        })?;
        if meta.shape.as_slice() != expected {
            return Err(DiarizationError::TensorShape {
                name: name.to_string(),
                got: meta.shape.clone(),
                expected: expected.to_vec(),
            });
        }
        let bytes = &self.backing.bytes()[meta.offset..meta.offset + meta.len];
        Ok((meta, bytes))
    }

    /// Zero-copy view of a tensor's raw little-endian `f32` bytes, for direct upload
    /// to the GPU. Asserts the shape so a transposed weight still fails loudly.
    pub fn tensor_bytes(&self, name: &str, expected: &[usize]) -> Result<&[u8]> {
        Ok(self.check(name, expected)?.1)
    }

    /// A tensor as `f32`. Zero-copy when the mapping is 4-byte aligned (it always is
    /// for a mapped file), decoded into a `Vec` otherwise.
    pub fn tensor(&self, name: &str, expected: &[usize]) -> Result<Cow<'_, [f32]>> {
        let (_, bytes) = self.check(name, expected)?;
        Ok(decode(bytes))
    }

    /// A tensor by name, without a shape assertion.
    pub fn get(&self, name: &str) -> Option<Cow<'_, [f32]>> {
        let meta = self.meta(name)?;
        Some(decode(&self.backing.bytes()[meta.offset..meta.offset + meta.len]))
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.meta(name).map(|m| m.shape.as_slice())
    }

    /// Total parameter count, for reporting.
    pub fn num_parameters(&self) -> usize {
        self.tensors.values().map(|m| m.shape.iter().product::<usize>()).sum()
    }
}

/// Little-endian `f32` bytes to `f32`, borrowed when the pointer is suitably aligned.
fn decode(bytes: &[u8]) -> Cow<'_, [f32]> {
    if cfg!(target_endian = "little") {
        if let Ok(v) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
            return Cow::Borrowed(v);
        }
    }
    Cow::Owned(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal safetensors image: `a: F32[2,3]`, `b: F32[2]`.
    fn image() -> Vec<u8> {
        let a: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b: Vec<u8> = [7.0f32, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let header = format!(
            "{{\"a\":{{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,{}]}},\"b\":{{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[{},{}]}}}}",
            a.len(),
            a.len(),
            a.len() + b.len()
        );
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&a);
        out.extend_from_slice(&b);
        out
    }

    #[test]
    fn from_bytes_exposes_tensors_and_checks_shapes() {
        let img = image();
        let w = Weights::from_bytes(&img).expect("parse");
        assert_eq!(w.len(), 2);
        assert_eq!(w.names().collect::<Vec<_>>(), vec!["a", "b"]);
        assert_eq!(w.shape("a"), Some(&[2, 3][..]));
        assert_eq!(w.num_parameters(), 8);

        // The decoded values are the little-endian payload, and `tensor_bytes` hands
        // out exactly the 24 bytes the device upload reads.
        assert_eq!(w.tensor("a", &[2, 3]).unwrap().as_ref(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(w.tensor_bytes("a", &[2, 3]).unwrap(), &img[img.len() - 32..img.len() - 8]);
        assert_eq!(w.get("b").unwrap().as_ref(), &[7.0, 8.0]);

        // shape mismatches keep failing loudly, which is the point of `tensor`
        assert!(w.tensor("a", &[3, 2]).is_err());
        assert!(w.tensor_bytes("a", &[6]).is_err());
        assert!(w.tensor("missing", &[1]).is_err());
    }

    #[test]
    fn dtype_is_validated() {
        let header = "{\"a\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
        let mut img = (header.len() as u64).to_le_bytes().to_vec();
        img.extend_from_slice(header.as_bytes());
        img.extend_from_slice(&[0u8; 4]);
        assert!(matches!(
            Weights::from_bytes(&img),
            Err(DiarizationError::TensorDtype { .. })
        ));
    }
}
