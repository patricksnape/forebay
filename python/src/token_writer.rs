//! Tokenized corpora written as Megatron shards (forebay.ingest.tokenize): any HuggingFace tokenizer.json, whole
//! batches encoded in parallel with the GIL released, each document's ids appended to `<prefix>NNNNN.bin` with its
//! length in the shard's `.idx` (Megatron's index, version 1), and optionally a loss mask beside it (`.loss`, one
//! byte per token, as datatrove writes).
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use tokenizers::EncodeOptions;

use crate::text::{encode_ids, load};

const MAGIC: &[u8] = b"MMIDIDX\x00\x00";

struct Shard {
    bin: BufWriter<File>,
    loss: Option<BufWriter<File>>,
    lens: Vec<i32>,
    tokens: u64,
}

struct State {
    shard: Option<Shard>,
    next: u32,
    files: Vec<String>,
    tokens: u64,
    documents: u64,
}

/// Writes documents' token ids as Megatron shards of about `shard_bytes` bytes each.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct TokenShardWriter {
    tokenizer: tokenizers::Tokenizer,
    pool: rayon::ThreadPool,
    dir: PathBuf,
    prefix: String,
    /// Bytes per id: 2 (uint16, Megatron code 8) or 4 (int32, code 4).
    width: usize,
    eos: Option<u32>,
    shard_tokens: u64,
    loss: bool,
    state: Mutex<State>,
}

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

impl TokenShardWriter {
    fn open_shard(&self, st: &mut State) -> PyResult<()> {
        let stem = self.dir.join(format!("{}{:05}", self.prefix, st.next));
        let bin = BufWriter::with_capacity(
            1 << 20,
            File::create(stem.with_extension("bin")).map_err(err)?,
        );
        let loss = if self.loss {
            Some(BufWriter::with_capacity(
                1 << 18,
                File::create(stem.with_extension("loss")).map_err(err)?,
            ))
        } else {
            // (a shard is its `.bin`, `.idx` and, when written, `.loss`: one left by an earlier run into this
            // directory would be indexed as this shard's mask)
            match std::fs::remove_file(stem.with_extension("loss")) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(err(e)),
                _ => None,
            }
        };
        st.files
            .push(stem.with_extension("bin").to_string_lossy().into_owned());
        st.next += 1;
        st.shard = Some(Shard {
            bin,
            loss,
            lens: Vec::new(),
            tokens: 0,
        });
        Ok(())
    }

    /// Flush the open shard and write its `.idx`.
    fn close_shard(&self, st: &mut State) -> PyResult<()> {
        let Some(mut sh) = st.shard.take() else {
            return Ok(());
        };
        sh.bin.flush().map_err(err)?;
        if let Some(l) = sh.loss.as_mut() {
            l.flush().map_err(err)?;
        }
        let path = PathBuf::from(st.files.last().expect("an open shard")).with_extension("idx");
        let mut w = BufWriter::new(File::create(path).map_err(err)?);
        let n = sh.lens.len() as u64;
        w.write_all(MAGIC).map_err(err)?;
        w.write_all(&1u64.to_le_bytes()).map_err(err)?;
        w.write_all(&[if self.width == 2 { 8u8 } else { 4u8 }])
            .map_err(err)?;
        w.write_all(&n.to_le_bytes()).map_err(err)?;
        w.write_all(&(n + 1).to_le_bytes()).map_err(err)?;
        for l in &sh.lens {
            w.write_all(&l.to_le_bytes()).map_err(err)?;
        }
        let mut at = 0i64;
        for l in &sh.lens {
            w.write_all(&at.to_le_bytes()).map_err(err)?;
            at += *l as i64 * self.width as i64;
        }
        for d in 0..=n as i64 {
            w.write_all(&d.to_le_bytes()).map_err(err)?;
        }
        w.flush().map_err(err)
    }
}

#[pymethods]
impl TokenShardWriter {
    #[new]
    #[pyo3(signature = (json, dir, *, prefix="", width=0, eos=None, shard_bytes=1 << 30, loss=false, threads=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        json: &str,
        dir: PathBuf,
        prefix: &str,
        width: usize,
        eos: Option<u32>,
        shard_bytes: u64,
        loss: bool,
        threads: usize,
    ) -> PyResult<Self> {
        let tokenizer = load(json)?;
        // The largest id written: the vocabulary's (added tokens included) or `eos`.
        let vocab = tokenizer.get_vocab_size(true) as u64;
        let largest = vocab.saturating_sub(1).max(eos.map_or(0, u64::from));
        let width = match width {
            0 if largest <= u16::MAX as u64 => 2,
            0 => 4,
            2 | 4 => width,
            w => {
                return Err(PyValueError::new_err(format!(
                    "token width {w}: 2 or 4 bytes"
                )));
            }
        };
        let most = if width == 2 {
            u16::MAX as u64
        } else {
            i32::MAX as u64
        };
        if largest > most {
            let what = if eos.is_some_and(|e| u64::from(e) == largest) {
                format!("eos={largest}")
            } else {
                format!("a vocabulary of {vocab}")
            };
            let ids = if width == 2 { "uint16" } else { "int32" };
            return Err(PyValueError::new_err(format!(
                "{what} does not fit {ids} ids"
            )));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("forebay-tokenize-{i}"))
            .build()
            .map_err(|e| PyValueError::new_err(format!("tokenizer threads: {e}")))?;
        std::fs::create_dir_all(&dir).map_err(err)?;
        Ok(TokenShardWriter {
            tokenizer,
            pool,
            dir,
            prefix: prefix.into(),
            width,
            eos,
            shard_tokens: (shard_bytes / width as u64).max(1),
            loss,
            state: Mutex::new(State {
                shard: None,
                next: 0,
                files: Vec::new(),
                tokens: 0,
                documents: 0,
            }),
        })
    }

    /// Bytes per id (2: uint16, 4: int32).
    #[getter]
    fn width(&self) -> usize {
        self.width
    }

    /// Append documents. With `prompts`, document `i` is `prompts[i]` (special tokens added as the tokenizer
    /// adds them) then `texts[i]` (none added), and the loss mask is 0 over the prompt and 1 over the rest;
    /// without, each text is encoded with its special tokens and every id counts. `eos` follows each document.
    #[pyo3(signature = (texts, prompts=None))]
    fn write(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        prompts: Option<Vec<String>>,
    ) -> PyResult<()> {
        if prompts.as_ref().is_some_and(|p| p.len() != texts.len()) {
            return Err(PyValueError::new_err("as many prompts as texts"));
        }
        let docs: Vec<(Vec<u32>, usize)> = py
            .detach(|| {
                let (whole, bare) = (EncodeOptions::default(), EncodeOptions::no_specials());
                self.pool.install(|| match &prompts {
                    None => texts
                        .par_iter()
                        .map(|t| Ok((encode_ids(&self.tokenizer, t, &whole)?, 0)))
                        .collect::<tokenizers::Result<Vec<_>>>(),
                    Some(ps) => ps
                        .par_iter()
                        .zip(&texts)
                        .map(|(p, t)| {
                            let mut ids = encode_ids(&self.tokenizer, p, &whole)?;
                            let n = ids.len();
                            ids.extend(encode_ids(&self.tokenizer, t, &bare)?);
                            Ok((ids, n))
                        })
                        .collect(),
                })
            })
            .map_err(|e| PyValueError::new_err(format!("tokenize: {e}")))?;
        let mut st = self.state.lock().unwrap();
        for (mut ids, masked) in docs {
            ids.extend(self.eos);
            if ids.is_empty() {
                continue;
            }
            if st.shard.is_none() {
                self.open_shard(&mut st)?;
            }
            let sh = st.shard.as_mut().expect("an open shard");
            // (an id past the width, from a tokenizer that emits ids outside its vocabulary, is an error before the
            // document is written, never an id cut to the width)
            let most = if self.width == 2 {
                u16::MAX as u32
            } else {
                i32::MAX as u32
            };
            if let Some(&id) = ids.iter().find(|&&id| id > most) {
                return Err(PyValueError::new_err(format!(
                    "token id {id} does not fit {} bytes",
                    self.width
                )));
            }
            if self.width == 2 {
                for &id in &ids {
                    sh.bin.write_all(&(id as u16).to_le_bytes()).map_err(err)?;
                }
            } else {
                for &id in &ids {
                    sh.bin.write_all(&(id as i32).to_le_bytes()).map_err(err)?;
                }
            }
            if let Some(l) = sh.loss.as_mut() {
                let mask: Vec<u8> = (0..ids.len()).map(|i| u8::from(i >= masked)).collect();
                l.write_all(&mask).map_err(err)?;
            }
            sh.lens.push(
                i32::try_from(ids.len()).map_err(|_| err("a document of more than 2^31 ids"))?,
            );
            sh.tokens += ids.len() as u64;
            let full = sh.tokens >= self.shard_tokens;
            st.tokens += ids.len() as u64;
            st.documents += 1;
            if full {
                self.close_shard(&mut st)?;
            }
        }
        Ok(())
    }

    /// Finish the open shard. Returns (the shards' `.bin` paths, documents, tokens).
    fn close(&self) -> PyResult<(Vec<String>, u64, u64)> {
        let mut st = self.state.lock().unwrap();
        self.close_shard(&mut st)?;
        Ok((st.files.clone(), st.documents, st.tokens))
    }

    /// Close the open shard's files as they are, so that they can be deleted (Windows refuses to delete an open
    /// file). Nothing to do after `close`.
    fn abort(&self) {
        self.state.lock().unwrap().shard = None;
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TokenShardWriter>()
}
