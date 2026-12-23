//! Tokenizers in Rust for the text stage (forebay.text.Tokenizer): any HuggingFace tokenizer.json
//! (the tokenizers crate transformers' fast tokenizers are built on), whole batches encoded in
//! parallel with the GIL released, padded / truncated to a fixed length.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::borrowed::Borrowed;
use forebay_plan::text::TextOp;
use rayon::prelude::*;
use tokenizers::{EncodeOptions, PaddingParams, PaddingStrategy, TruncationParams};

/// The tokenizer of a tokenizer.json's text, of format version 1.0 or 2.0.
pub(crate) fn load(json: &str) -> PyResult<tokenizers::Tokenizer> {
    tokenizers::from_str(json).map_err(|e| PyValueError::new_err(format!("tokenizer.json: {e}")))
}

/// The token ids of one text, encoded on the calling thread.
pub(crate) fn encode_ids(
    tokenizer: &tokenizers::Tokenizer,
    text: &str,
    options: &EncodeOptions,
) -> tokenizers::Result<Vec<u32>> {
    let encodings = tokenizer.encode(text, options).wait()?;
    Ok(encodings.iter().flat_map(|e| e.ids()).copied().collect())
}

/// A tokenizer.json tokenizer with fixed-length output: int64 [texts, max_length] (truncated keeping
/// the post-processor's special tokens; padded with `pad_id`).
#[pyclass(module = "forebay._forebay", frozen)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    options: EncodeOptions,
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
        let inner = load(json)?;
        // (the parameters are non-exhaustive structs, set field by field)
        let mut truncation = TruncationParams::default();
        truncation.max_length = max_length;
        let mut padding = PaddingParams::default();
        padding.strategy = PaddingStrategy::Fixed(max_length);
        padding.pad_id = pad_id;
        let options = EncodeOptions::default()
            .with_truncation(truncation)
            .with_padding(padding);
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
            inner,
            options,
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
                Some(pool) => pool.install(|| {
                    texts
                        .par_iter()
                        .map(|t| encode_ids(&self.inner, t, &self.options))
                        .collect::<tokenizers::Result<Vec<_>>>()
                }),
                None => texts
                    .iter()
                    .map(|t| encode_ids(&self.inner, t, &self.options))
                    .collect(),
            })
            .map_err(|e| PyValueError::new_err(format!("tokenize: {e}")))?;
        let mut out = Vec::with_capacity(n * self.max_length * 8);
        for ids in &enc {
            for k in 0..self.max_length {
                let id = ids.get(k).copied().unwrap_or(self.pad_id);
                out.extend_from_slice(&(id as i64).to_le_bytes());
            }
        }
        Ok((PyBytes::new(py, &out), "<i8", vec![n, self.max_length]))
    }
}

/// The text stage's ops (forebay_plan::text), applied to a string column's rows.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct TextOps {
    ops: Vec<TextOp>,
}

#[pymethods]
impl TextOps {
    #[new]
    fn new(ops: Vec<TextOp>) -> Self {
        TextOps { ops }
    }

    /// `text` with the ops applied as the use with draw key `draw` (int64).
    fn apply(&self, text: &str, draw: i64) -> String {
        forebay_plan::text::apply(text, &self.ops, draw as u64)
    }

    /// The texts of `rows` (int64) of a string column stored as `offsets` (int64, one more than the rows) and
    /// UTF-8 `data` (uint8), `valid` (uint8 per row, None: all valid; an invalid row is ""), each with the ops
    /// applied as the use with the matching draw key of `draws` (int64). The column's arrays are read in place.
    #[pyo3(signature = (offsets, data, valid, rows, draws))]
    fn take(
        &self,
        py: Python<'_>,
        offsets: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
        valid: Option<&Bound<'_, PyAny>>,
        rows: &Bound<'_, PyAny>,
        draws: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<String>> {
        let offs = Borrowed::<i64>::get(offsets, "TextOps.take(offsets)")?;
        let data = Borrowed::<u8>::get(data, "TextOps.take(data)")?;
        let valid = valid
            .map(|v| Borrowed::<u8>::get(v, "TextOps.take(valid)"))
            .transpose()?;
        let rows = Borrowed::<i64>::get(rows, "TextOps.take(rows)")?;
        let pos = Borrowed::<i64>::get(draws, "TextOps.take(draws)")?;
        let (offs, data, rows, pos) = (offs.slice(), data.slice(), rows.slice(), pos.slice());
        let valid = valid.as_ref().map(|v| v.slice());
        if rows.len() != pos.len() {
            return Err(PyValueError::new_err(format!(
                "TextOps.take: {} rows, {} draw keys",
                rows.len(),
                pos.len()
            )));
        }
        let n = offs.len().saturating_sub(1);
        if valid.is_some_and(|v| v.len() < n) {
            return Err(PyValueError::new_err(format!(
                "TextOps.take: {} valid flags for {n} rows",
                valid.map_or(0, |v| v.len())
            )));
        }
        py.detach(|| {
            rows.iter()
                .zip(pos)
                .map(|(&r, &p)| {
                    let r = usize::try_from(r)
                        .ok()
                        .filter(|&r| r < n)
                        .ok_or_else(|| format!("row {r} of {n}"))?;
                    let text = if valid.is_some_and(|v| v[r] == 0) {
                        ""
                    } else {
                        let (a, b) = (offs[r] as usize, offs[r + 1] as usize);
                        let bytes = data
                            .get(a..b)
                            .ok_or_else(|| format!("row {r}: bytes {a}..{b} of {}", data.len()))?;
                        std::str::from_utf8(bytes).map_err(|e| format!("row {r}: {e}"))?
                    };
                    Ok(forebay_plan::text::apply(text, &self.ops, p as u64))
                })
                .collect::<Result<Vec<String>, String>>()
        })
        .map_err(|e| PyValueError::new_err(format!("text column: {e}")))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    m.add_class::<TextOp>()?;
    m.add_class::<TextOps>()
}
