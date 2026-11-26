//! Tokenizers in Rust for the text stage (forebay.Tokenizer): any HuggingFace tokenizer.json
//! (the tokenizers crate transformers' fast tokenizers are built on), whole batches encoded in
//! parallel with the GIL released, padded / truncated to a fixed length.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tokenizers::{PaddingParams, PaddingStrategy, TruncationParams};

/// A tokenizer.json tokenizer with fixed-length output: int64 [texts, max_length] (truncated keeping
/// the post-processor's special tokens; padded with `pad_id`).
#[pyclass(module = "forebay._forebay", frozen)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    max_length: usize,
}

#[pymethods]
impl Tokenizer {
    #[new]
    #[pyo3(signature = (json, *, max_length, pad_id=0))]
    fn new(json: &str, max_length: usize, pad_id: u32) -> PyResult<Self> {
        let mut t: tokenizers::Tokenizer = json
            .parse()
            .map_err(|e| PyValueError::new_err(format!("tokenizer.json: {e}")))?;
        t.with_truncation(Some(TruncationParams {
            max_length,
            ..Default::default()
        }))
        .map_err(|e| PyValueError::new_err(format!("tokenizer truncation: {e}")))?;
        t.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(max_length),
            pad_id,
            ..Default::default()
        }));
        Ok(Tokenizer {
            inner: t,
            max_length,
        })
    }

    /// Token ids of `texts` as (int64 bytes, dtype, [len(texts), max_length]).
    fn encode<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
    ) -> PyResult<(Bound<'py, PyBytes>, &'static str, Vec<usize>)> {
        let n = texts.len();
        let enc = py
            .detach(|| self.inner.encode_batch(texts, true))
            .map_err(|e| PyValueError::new_err(format!("tokenize: {e}")))?;
        let mut out = Vec::with_capacity(n * self.max_length * 8);
        for e in &enc {
            let ids = e.get_ids();
            for k in 0..self.max_length {
                out.extend_from_slice(&(ids.get(k).copied().unwrap_or(0) as i64).to_le_bytes());
            }
        }
        Ok((PyBytes::new(py, &out), "<i8", vec![n, self.max_length]))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()
}
