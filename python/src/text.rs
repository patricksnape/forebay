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
    pad_id: u32,
    /// Encoding threads: None encodes on the calling thread (a pipeline maps the text stage a batch
    /// ahead on its helper thread: rayon's whole pool spinning per batch took CPU from the decode
    /// threads, -3% on CLIP); Some(pool) for standalone batches.
    pool: Option<rayon::ThreadPool>,
}

#[pymethods]
impl Tokenizer {
    #[new]
    #[pyo3(signature = (json, *, max_length, pad_id=0, threads=1))]
    fn new(json: &str, max_length: usize, pad_id: u32, threads: usize) -> PyResult<Self> {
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
        let pool = if threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("forebay-tokenize-{i}"))
                    .build()
                    .map_err(|e| PyValueError::new_err(format!("tokenizer threads: {e}")))?,
            )
        } else {
            None
        };
        Ok(Tokenizer {
            inner: t,
            max_length,
            pad_id,
            pool,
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
            .detach(|| match &self.pool {
                Some(pool) => pool.install(|| self.inner.encode_batch(texts, true)),
                None => texts
                    .iter()
                    .map(|t| self.inner.encode(t.as_str(), true))
                    .collect::<tokenizers::Result<Vec<_>>>(),
            })
            .map_err(|e| PyValueError::new_err(format!("tokenize: {e}")))?;
        let mut out = Vec::with_capacity(n * self.max_length * 8);
        for e in &enc {
            let ids = e.get_ids();
            for k in 0..self.max_length {
                let id = ids.get(k).copied().unwrap_or(self.pad_id);
                out.extend_from_slice(&(id as i64).to_le_bytes());
            }
        }
        Ok((PyBytes::new(py, &out), "<i8", vec![n, self.max_length]))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()
}
