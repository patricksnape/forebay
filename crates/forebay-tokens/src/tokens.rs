//! Token lane: fixed-length windows of token shards as `int32 [B, seq + 1]` batches (LLM pretraining).
//!
//! A row of the dataset is a token shard (a blob of `token_bytes`-wide ids) and its source; the plan
//! ([`forebay_plan::tokens`]) picks each sample's window, with chunks of windows read once and windows shuffled within
//! pools of chunks. A worker thread reads the chunks the next steps need (each chunk once, its shard spans in
//! parallel), keeps a chunk until its source's stream has passed its pool, and copies each window's tokens into the
//! batch. On the GPU the batch is staged in pinned memory and uploaded on the lane's stream, with a ready event.
use std::borrow::Borrow;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DevicePtr, sys};
use forebay_core::arena::Region;
use forebay_core::fxhash::{FastMap, FastSet};
use forebay_core::logger::Wait;
use forebay_gpu::pinned::PinnedRegion;
use forebay_io::{Read, Scheduler};
use forebay_plan::Last;
use forebay_plan::packing::{Bin, DocConfig, DocPlan};
use forebay_plan::tokens::{Source, TokenConfig, TokenPlan, Window};

use crate::{Error, Result};
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Waiting,
};
use forebay_runtime::failures::{FailureLog, Why};
use forebay_runtime::group::{GroupPlan, PlanFeed};
use forebay_runtime::rows::Locs;
use forebay_source::example::{self, Policy, Resolution};
use forebay_source::{Engine, Group, ReadyFeed, Start, Stop};

/// A token lane's settings.
#[derive(Debug, Clone)]
pub struct TokenLaneConfig {
    pub uri: String,
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    /// The blob column of token ids.
    pub column: String,
    /// Each row's source (0 .. sources), the rows of a source in stream order; [`UNSELECTED`] leaves a row out of
    /// every stream (`Plan(rows=)`): no window holds any of its tokens.
    pub sources: Vec<u32>,
    /// Each source's weight.
    pub weights: Vec<f64>,
    /// Later phases of the blend: from each step on, the sources' weights then (`Schedule`). Each source's stream
    /// goes on from where the phases before left it.
    pub phases: Vec<(u64, Vec<f64>)>,
    /// Where each block of samples places each source's share.
    pub spread: forebay_plan::blend::Spread,
    /// Bytes per token id (2: uint16, 4: uint32 / int32).
    pub token_bytes: usize,
    pub seq: u64,
    pub chunk: u64,
    pub pool: u64,
    pub block: u64,
    pub seed: u64,
    /// Storage order instead of the shuffle.
    pub ordered: bool,
    /// Shuffle each source's documents every epoch before cutting windows ([`forebay_plan::tokens`]).
    pub shuffle_documents: bool,
    /// This rank's samples per step.
    pub batch: usize,
    pub rank: forebay_runtime::Rank,
    pub start_step: u64,
    pub device: Device,
    /// Steps read ahead of the one being assembled.
    pub lookahead: usize,
    pub max_batches_out: usize,
    pub io_limit: usize,
    pub tuning: forebay_runtime::Tuning,
    /// Document boundaries to deliver.
    pub docs: DocSpec,
    /// Fill-in-the-middle, per document segment of each window.
    pub fim: Option<FimSpec>,
    /// Deliver the loss mask of the targets (the dataset's `loss_mask` column).
    pub loss_mask: bool,
    /// Pack whole documents into each sample ([`forebay_plan::packing`]), padding with this id; `chunk` then counts
    /// documents and `pool` chunks (`u64::MAX`: the whole epoch). `None`: windows of the stream.
    pub packing: Option<i32>,
    /// Deliver int64 ids (else int32).
    pub int64: bool,
    /// An epoch's last step when the epoch's samples are not a multiple of the global batch.
    pub last: Last,
    /// What a sample whose tokens cannot be read becomes ([`forebay_source::example`]).
    pub failures: Policy,
    /// Where such samples are recorded.
    pub failure_log: FailureLog,
}

/// The source of a row that is in no stream.
pub const UNSELECTED: u32 = u32::MAX;

/// How stream positions fall into steps and epochs: an epoch is `per_epoch` samples (every source's windows once).
/// [`Last::Wrap`]: one continuous stream, position `p` is sample `p` of the plan. [`Last::Drop`] / [`Last::Partial`]:
/// every epoch owns whole steps; step `t`'s positions are `[t * global, (t + 1) * global)`, and in an epoch's last
/// step those past its end are skipped (Drop: the step is not planned) or padding (Partial: the epoch's first
/// samples again, which [`Steps::valid`] leaves out).
#[derive(Debug, Clone, Copy)]
pub struct Steps {
    pub per_epoch: u64,
    pub global: u64,
    pub last: Last,
}

impl Steps {
    /// Steps of an epoch under Drop / Partial.
    fn owned(&self) -> u64 {
        match self.last {
            Last::Drop => self.per_epoch / self.global,
            _ => self.per_epoch.div_ceil(self.global),
        }
    }

    /// The first step of epoch `e`: under Wrap the step holding its first position (an epoch's last step carries
    /// on into the next), else the epoch's own first step.
    pub fn epoch_first_step(&self, e: u64) -> u64 {
        match self.last {
            Last::Wrap => {
                ((e as u128 * self.per_epoch as u128).div_ceil(self.global as u128)) as u64
            }
            _ => e * self.owned(),
        }
    }

    /// The samples a training epoch delivers over every rank: one pass's (`Last::Drop`: its whole steps').
    pub fn epoch_samples(&self) -> u64 {
        match self.last {
            Last::Drop => self.owned() * self.global,
            _ => self.per_epoch,
        }
    }

    /// The global epoch of stream position `p`.
    pub fn epoch_of(&self, p: u64) -> u64 {
        match self.last {
            Last::Wrap => p / self.per_epoch.max(1),
            _ => p / self.global / self.owned().max(1),
        }
    }

    /// The plan's sample at stream position `p` (its position in the plan's stream of every source's windows).
    pub fn sample(&self, p: u64) -> u64 {
        if self.last == Last::Wrap {
            return p;
        }
        let k = self.owned().max(1);
        let (e, q) = (
            p / self.global / k,
            (p / self.global % k) * self.global + p % self.global,
        );
        e * self.per_epoch
            + if q < self.per_epoch {
                q
            } else {
                q % self.per_epoch
            }
    }

    /// Real (not padding) samples of rank `rank` of `size` in step `t`: the local batch but in a Partial epoch's
    /// last step, whose real samples fill the start of the global batch (each rank's a prefix of its slice).
    pub fn valid(&self, t: u64, size: u64, rank: u64) -> u64 {
        let b = self.global / size;
        if self.last != Last::Partial {
            return b;
        }
        let k = t % self.owned().max(1);
        let real = self
            .per_epoch
            .saturating_sub(k * self.global)
            .min(self.global);
        real.saturating_sub(rank * b).min(b)
    }
}

/// Which document boundaries a token batch carries, and where they come from: the dataset's document index (its
/// files' ends, and Megatron / datatrove document arrays), and after each `eos` id when one is given.
#[derive(Debug, Clone, Default)]
pub struct DocSpec {
    pub eos: Option<i32>,
    /// `cu_seqlens` over the flattened inputs `[B * seq]`, and `max_seqlen` (FlashAttention's varlen form).
    pub cu_seqlens: bool,
    /// `segment_ids [B, seq]`: each input's document within its window, from 0.
    pub segment_ids: bool,
    /// `position_ids [B, seq]`: each input's position within its document.
    pub position_ids: bool,
}

impl DocSpec {
    pub fn any(&self) -> bool {
        self.cu_seqlens || self.segment_ids || self.position_ids
    }
}

/// Fill-in-the-middle (Bavarian et al., 2022), as Megatron's FIM dataset applies it: each document segment of a
/// window is, with probability `rate`, cut at two uniform points into prefix, middle and suffix and rewritten as
/// `prefix_id prefix suffix_id suffix middle_id middle` (PSM), or with probability `spm_rate` of those as
/// `prefix_id suffix_id suffix middle_id prefix middle` (SPM). A trailing `eos` stays last. The rewritten window
/// is cut back to its length.
#[derive(Debug, Clone)]
pub struct FimSpec {
    pub rate: f64,
    pub spm_rate: f64,
    pub prefix: i32,
    pub middle: i32,
    pub suffix: i32,
}

/// The segment starts of a window (`tok`, `seq + 1` ids), 0 first, after its FIM rewrite (in place) when `fim` is
/// given. `doc_starts`: the starts the document index places in `(0, len)`. `draw(k)`: segment `k`'s random draws.
pub fn shape_window(
    tok: &mut [i32],
    doc_starts: &[usize],
    eos: Option<i32>,
    fim: Option<&FimSpec>,
    draw: impl Fn(u32) -> [u32; 4],
) -> Vec<usize> {
    let len = tok.len();
    let mut starts: Vec<usize> = std::iter::once(0)
        .chain(doc_starts.iter().copied().filter(|&x| x > 0 && x < len))
        .chain(eos.into_iter().flat_map(|e| {
            tok.iter()
                .enumerate()
                .filter(move |&(p, &t)| t == e && p + 1 < len)
                .map(|(p, _)| p + 1)
        }))
        .collect();
    starts.sort_unstable();
    starts.dedup();
    let Some(f) = fim else {
        return starts;
    };
    let unit = |x: u32| x as f64 / 4_294_967_296.0;
    let mut out: Vec<i32> = Vec::with_capacity(len + 3 * starts.len());
    let mut new_starts = Vec::with_capacity(starts.len());
    for (k, &a) in starts.iter().enumerate() {
        let b = starts.get(k + 1).copied().unwrap_or(len);
        let seg = &tok[a..b];
        new_starts.push(out.len());
        let r = draw(k as u32);
        if unit(r[0]) >= f.rate {
            out.extend_from_slice(seg);
            continue;
        }
        let tail = eos.filter(|&e| seg.last() == Some(&e));
        let body = if tail.is_some() {
            &seg[..seg.len() - 1]
        } else {
            seg
        };
        let n = body.len() as u64;
        let (i, j) = (
            (r[1] as u64 % (n + 1)) as usize,
            (r[2] as u64 % (n + 1)) as usize,
        );
        let (lo, hi) = (i.min(j), i.max(j));
        let (pre, mid, suf) = (&body[..lo], &body[lo..hi], &body[hi..]);
        if unit(r[3]) < f.spm_rate {
            out.extend_from_slice(&[f.prefix, f.suffix]);
            out.extend_from_slice(suf);
            out.push(f.middle);
            out.extend_from_slice(pre);
            out.extend_from_slice(mid);
        } else {
            out.push(f.prefix);
            out.extend_from_slice(pre);
            out.push(f.suffix);
            out.extend_from_slice(suf);
            out.push(f.middle);
            out.extend_from_slice(mid);
        }
        out.extend(tail);
    }
    tok.copy_from_slice(&out[..len]);
    new_starts.retain(|&x| x < len);
    new_starts
}

/// Each source's document starts in its stream (sorted, after 0): the start of each file, and of each row that does
/// not continue the one before it (a row left out between them), and the ends its files' document arrays record
/// (Megatron's `doc_lengths` + `doc_index`, datatrove's `doc_ends`).
fn doc_starts(
    cfg: &TokenLaneConfig,
    dir: &std::path::Path,
    rows_of: &[Vec<u64>],
    locs: &Locs,
    transport: &Arc<dyn forebay_io::Transport>,
    rt: &tokio::runtime::Runtime,
) -> Result<Vec<Vec<u64>>> {
    let m = forebay_runtime::rows::open_manifest(dir)?;
    let names: Vec<String> = if m.blob("doc_lengths").is_some() && m.blob("doc_index").is_some() {
        vec!["doc_lengths".into(), "doc_index".into()]
    } else if m.blob("doc_ends").is_some() {
        vec!["doc_ends".into()]
    } else {
        vec![]
    };
    let dl = if names.is_empty() {
        None
    } else {
        Some(forebay_runtime::rows::manifest_locs(dir, &names, &cfg.uri)?)
    };
    let biggest = match &dl {
        Some((_, l)) => (0..l.len() as u64)
            .map(|r| l.row(r).iter().map(|x| x.2 as usize).sum::<usize>())
            .max()
            .unwrap_or(0),
        None => 0,
    };
    let sched = Scheduler::new(
        transport.clone(),
        forebay_core::Arena::heap(biggest + (1 << 20)),
        forebay_io::Config::default(),
    );
    let read = |objects: &[Arc<str>], (o, off, n): (u32, u64, u32)| -> Result<Vec<u8>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let r = Read::new(objects[o as usize].clone(), off..off + n as u64);
        let b = rt
            .block_on(sched.read(r))
            .map_err(|e| Error::Read(e.to_string()))?;
        Ok(b.to_vec())
    };
    let tb = cfg.token_bytes as u64;
    // Each row's first token in its file (a file's rows are consecutive pieces of it).
    let mut first_token = Vec::with_capacity(locs.len());
    let (mut acc, mut last_obj) = (0u64, None);
    for r in 0..locs.len() as u64 {
        let (obj, _, len) = locs.at(r, 0);
        if last_obj != Some(obj) {
            acc = 0;
        }
        first_token.push(acc);
        acc += len as u64 / tb;
        last_obj = Some(obj);
    }
    let mut out = Vec::with_capacity(rows_of.len());
    // (the document ends of the file last read: every piece of a file points at its file's arrays)
    let mut ends_of: Option<(u32, Vec<u64>)> = None;
    for rows in rows_of {
        let mut starts = Vec::new();
        // `at`: the row's first token in the source's stream; `prev`: the previous row's file and its end there.
        let (mut at, mut prev) = (0u64, None);
        for &r in rows {
            let (obj, _, len) = locs.at(r, 0);
            let (ft, n) = (first_token[r as usize], len as u64 / tb);
            // A row that does not continue the previous one in its file starts a document.
            if prev != Some((obj, ft)) && at > 0 {
                starts.push(at);
            }
            if let Some((objects, l)) = &dl {
                if ends_of.as_ref().is_none_or(|(o, _)| *o != obj) {
                    let ends: Vec<u64> = if names.len() == 2 {
                        let lens = read(objects, l.at(r, 0))?;
                        let idx = read(objects, l.at(r, 1))?;
                        let mut prefix = vec![0u64];
                        for c in lens.as_chunks::<4>().0 {
                            prefix.push(
                                prefix.last().unwrap() + i32::from_le_bytes(*c).max(0) as u64,
                            );
                        }
                        idx.as_chunks::<8>()
                            .0
                            .iter()
                            .skip(1)
                            .map(|c| {
                                prefix
                                    [(i64::from_le_bytes(*c).max(0) as usize).min(prefix.len() - 1)]
                            })
                            .collect()
                    } else {
                        let e = read(objects, l.at(r, 0))?;
                        e.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| u64::from_le_bytes(*c))
                            .collect()
                    };
                    ends_of = Some((obj, ends));
                }
                let (_, ends) = ends_of.as_ref().expect("read above");
                // (the file's document ends inside this row, as tokens of the stream)
                starts.extend(
                    ends.iter()
                        .filter(|&&e| e > ft && e <= ft + n)
                        .map(|&e| at + e - ft),
                );
            }
            prev = Some((obj, ft + n));
            at += n;
        }
        starts.sort_unstable();
        starts.dedup();
        out.push(starts);
    }
    Ok(out)
}

impl TokenLaneConfig {
    /// Bytes per delivered id.
    pub fn id_bytes(&self) -> usize {
        if self.int64 { 8 } else { 4 }
    }

    pub fn id_dtype(&self) -> DType {
        if self.int64 { DType::I64 } else { DType::I32 }
    }

    pub fn new(uri: impl Into<String>, batch: usize, seq: u64, sources: Vec<u32>) -> Self {
        let n = sources
            .iter()
            .filter(|&&s| s != UNSELECTED)
            .max()
            .map_or(1, |&m| m as usize + 1);
        TokenLaneConfig {
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            column: "tokens".into(),
            sources,
            weights: vec![1.0; n],
            phases: Vec::new(),
            spread: Default::default(),
            token_bytes: 4,
            seq,
            chunk: 0,
            pool: 64,
            block: 4096,
            seed: 0,
            ordered: false,
            shuffle_documents: false,
            batch,
            rank: Default::default(),
            start_step: 0,
            device: Device::Cpu,
            lookahead: 4,
            max_batches_out: 4,
            io_limit: 32,
            tuning: Default::default(),
            docs: DocSpec::default(),
            fim: None,
            loss_mask: false,
            packing: None,
            int64: true,
            last: Last::Wrap,
            failures: Policy::default(),
            failure_log: FailureLog::default(),
        }
    }

    /// Windows per chunk: `chunk`, else about 1 MiB of tokens.
    fn chunk_windows(&self) -> u64 {
        if self.chunk > 0 {
            return self.chunk;
        }
        ((1u64 << 20) / (self.seq * self.token_bytes as u64)).max(1)
    }
}

/// One step's batch.
pub struct TokenBatch {
    pub step: u64,
    /// Real samples: the first `valid` of the batch (the rest is a [`Last::Partial`] epoch's padding: zeros).
    pub valid: usize,
    /// `int32 [B, seq + 1]`: inputs are `[:, :-1]`, next-token targets `[:, 1:]`.
    pub tokens: BatchTensor,
    /// Each sample's global position, source, window in the source (its first token is `window * seq`), and the
    /// source's epoch.
    pub positions: Vec<u64>,
    pub sources: Vec<u32>,
    pub windows: Vec<u64>,
    pub epochs: Vec<u64>,
    /// Each sample's dataset row: the shard holding its first token.
    pub rows: Vec<u64>,
    /// Document boundaries of the real samples' inputs (None unless asked for): int32 `cu_seqlens` over the flattened
    /// `[valid * seq]` inputs and its longest segment, and int32 `segment_ids` / `position_ids` as `[B, seq]`.
    pub cu_seqlens: Option<BatchTensor>,
    pub max_seqlen: i32,
    pub segment_ids: Option<BatchTensor>,
    pub position_ids: Option<BatchTensor>,
    /// float32 `[B, seq]`: 1 where the target (`tokens[:, 1:]`) counts in the loss (None unless asked for).
    pub loss_mask: Option<BatchTensor>,
    /// Each sample's targets that count in the loss (empty without a loss mask).
    pub supervised: Vec<u32>,
    /// Real samples whose tokens could not be read. Each is another of the batch, whole: its ids, boundaries, mask and
    /// all of the above; or, when listed in `zeroed`, itself with zeros for ids.
    pub failures: usize,
    pub zeroed: Vec<usize>,
}

/// A chunk's tokens in its source's stream: `[first, first + bytes.len() / token_bytes)`.
struct Chunk {
    first: u64,
    bytes: Vec<u8>,
    /// The loss mask of its ids, one byte each (with `loss_mask`).
    loss: Vec<u8>,
    /// Why it could not be read: it holds nothing then, and its samples fail.
    failed: Option<Why>,
}

/// An assembled step, staged on the host.
struct Staged {
    step: u64,
    valid: usize,
    region: Arc<PinnedRegion>,
    positions: Vec<u64>,
    sources: Vec<u32>,
    windows: Vec<u64>,
    epochs: Vec<u64>,
    rows: Vec<u64>,
    /// The values in the region's `cu_seqlens`.
    cu: usize,
    max_seqlen: i32,
    supervised: Vec<u32>,
    failures: usize,
    zeroed: Vec<usize>,
}

/// What a staging region holds: the ids, then the companions asked for, each at its byte offset.
#[derive(Debug, Clone, Copy)]
struct Layout {
    ids: usize,
    loss: Option<usize>,
    seg: Option<usize>,
    pos: Option<usize>,
    cu: Option<usize>,
    /// The bytes of one `[batch, seq]` companion.
    companion: usize,
    bytes: usize,
}

impl Layout {
    fn of(cfg: &TokenLaneConfig) -> Layout {
        let ids = cfg.batch * (cfg.seq as usize + 1) * cfg.id_bytes();
        let companion = cfg.batch * cfg.seq as usize * 4;
        let mut bytes = ids;
        let mut place = |on: bool, n: usize| {
            on.then(|| {
                bytes += n;
                bytes - n
            })
        };
        let loss = place(cfg.loss_mask, companion);
        let seg = place(cfg.docs.segment_ids, companion);
        let pos = place(cfg.docs.position_ids, companion);
        // (at most a segment per id, and the end)
        let cu = place(cfg.docs.cu_seqlens, companion + 4);
        Layout {
            ids,
            loss,
            seg,
            pos,
            cu,
            companion,
            bytes,
        }
    }
}

/// The output buffers of a batch's ids and of its companions.
struct Pools {
    ids: BufferPool,
    /// `loss_mask`, `segment_ids`, `position_ids` and `cu_seqlens`.
    companions: [Option<BufferPool>; 4],
}

impl Pools {
    fn new(ctx: &Arc<CudaContext>, layout: &Layout, cap: usize, waiting: &Waiting) -> Pools {
        let pool = |bytes| BufferPool::new(ctx.clone(), bytes, cap, waiting);
        let Layout { loss, seg, pos, .. } = *layout;
        let n = layout.companion;
        Pools {
            ids: pool(layout.ids),
            companions: [
                loss.map(|_| pool(n)),
                seg.map(|_| pool(n)),
                pos.map(|_| pool(n)),
                layout.cu.map(|_| pool(n + 4)),
            ],
        }
    }

    fn close(&self) {
        self.ids.close();
        self.companions.iter().flatten().for_each(BufferPool::close);
    }
}

struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    pools: Arc<Pools>,
    /// Staging regions whose upload is queued: returned to the worker once their event completes.
    inflight: VecDeque<(CudaEvent, Arc<PinnedRegion>)>,
}

/// What a token plan is computed from: two configurations with the same key plan the same samples in the same
/// steps, whatever they deliver of each (document boundaries, FIM, loss masks) and wherever they run.
#[derive(Debug, Clone, PartialEq)]
struct PlanKey {
    uri: String,
    column: String,
    sources: Vec<u32>,
    weights: Vec<f64>,
    phases: Vec<(u64, Vec<f64>)>,
    spread: forebay_plan::blend::Spread,
    token_bytes: usize,
    seq: u64,
    chunk: u64,
    pool: u64,
    block: u64,
    seed: u64,
    ordered: bool,
    shuffle_documents: bool,
    packing: bool,
    global: u64,
    last: Last,
}

impl PlanKey {
    fn of(cfg: &TokenLaneConfig) -> Self {
        PlanKey {
            uri: cfg.uri.clone(),
            column: cfg.column.clone(),
            sources: cfg.sources.clone(),
            weights: cfg.weights.clone(),
            phases: cfg.phases.clone(),
            spread: cfg.spread,
            token_bytes: cfg.token_bytes,
            seq: cfg.seq,
            chunk: cfg.chunk,
            pool: cfg.pool,
            block: cfg.block,
            seed: cfg.seed,
            ordered: cfg.ordered,
            shuffle_documents: cfg.shuffle_documents,
            packing: cfg.packing.is_some(),
            global: cfg.batch as u64 * cfg.rank.size,
            last: cfg.last,
        }
    }
}

/// A token dataset's plan, computed once: the windows or packed bins of every source, each source's rows and
/// document starts, and how positions fall into steps and training epochs. The planner that previews it and every
/// lane that reads it share one (`open_with`), so a large corpus is packed once and every consumer reads the same
/// samples. A source epoch is packed when first reached, and its packing is kept while it is in use.
pub struct TokenPlans {
    key: PlanKey,
    pub plan: Arc<TokenPlan>,
    /// The packing plan, when samples are packed documents.
    pub docs_plan: Option<Arc<DocPlan>>,
    /// Each source's rows (shards), in stream order.
    pub rows_of: Arc<Vec<Vec<u64>>>,
    /// Each source's document starts: read when the plan packs or shuffles documents, else when a lane first
    /// delivers boundaries or applies FIM.
    doc_starts: std::sync::OnceLock<Arc<Vec<Vec<u64>>>>,
    /// How stream positions fall into steps and epochs.
    pub steps: Steps,
}

impl TokenPlans {
    /// Each source's samples in its first epoch (its first epoch's bins, when packing): one training epoch.
    pub fn per_epoch(&self) -> Vec<u64> {
        match &self.docs_plan {
            Some(dp) => dp.bins(),
            None => self.plan.windows(),
        }
    }

    /// The source epochs packed so far (each packed once; 0 without packing).
    pub fn packs(&self) -> u64 {
        self.docs_plan.as_ref().map_or(0, |dp| dp.packs())
    }

    /// The source epochs packed again after they left the kept ones (0 without packing).
    pub fn repacks(&self) -> u64 {
        self.docs_plan.as_ref().map_or(0, |dp| dp.repacks())
    }
}

/// A token dataset opened for planning: its plan, and where each source's shards are.
pub struct Opened {
    pub plan: Arc<TokenPlan>,
    pub transport: Arc<dyn forebay_io::Transport>,
    pub objects: Vec<Arc<str>>,
    pub(crate) locs: Locs,
    /// Each source's rows (shards), in stream order.
    pub rows_of: Arc<Vec<Vec<u64>>>,
    /// Each source's document starts, when the lane delivers boundaries or applies FIM (else empty).
    pub doc_starts: Arc<Vec<Vec<u64>>>,
    /// Each row's loss mask location, when the lane delivers it.
    pub(crate) loss_locs: Option<Locs>,
    /// The packing plan, when samples are packed documents.
    pub docs_plan: Option<Arc<DocPlan>>,
    /// How stream positions fall into steps and epochs.
    pub steps: Steps,
    /// The plan the fields above come from, for another consumer to share.
    pub plans: Arc<TokenPlans>,
}

/// What a sample position holds: a window of the stream, or packed documents.
#[derive(Debug, Clone)]
pub enum Item {
    Window(Window),
    Bin(Bin),
}

impl Item {
    pub fn source(&self) -> u32 {
        match self {
            Item::Window(w) => w.source,
            Item::Bin(b) => b.source,
        }
    }

    pub fn index(&self) -> u64 {
        match self {
            Item::Window(w) => w.index,
            Item::Bin(b) => b.index,
        }
    }

    pub fn epoch(&self) -> u64 {
        match self {
            Item::Window(w) => w.epoch,
            Item::Bin(b) => b.epoch,
        }
    }
}

/// The token plan's groups: each rank's positions of a step, with the window or packed bin at each. The lane's
/// worker plans its steps from them, and the previews read the same.
#[derive(Clone)]
pub struct TokenGroups {
    plan: Arc<TokenPlan>,
    docs_plan: Option<Arc<DocPlan>>,
    steps: Steps,
    /// This rank's slots per step.
    local: u64,
    rank: forebay_runtime::Rank,
}

impl TokenGroups {
    /// The sample at stream position `p`.
    pub fn item(&self, p: u64) -> Item {
        let q = self.steps.sample(p);
        match &self.docs_plan {
            Some(dp) => Item::Bin(dp.sample(q)),
            None => Item::Window(self.plan.window(q)),
        }
    }

    /// This rank's positions of step `t`.
    pub fn positions(&self, t: u64) -> std::ops::Range<u64> {
        let first = t * self.local * self.rank.size + self.rank.rank * self.local;
        first..first + self.local
    }

    /// Real samples of this rank in step `t` ([`Steps::valid`]).
    pub fn valid(&self, t: u64) -> u64 {
        self.steps.valid(t, self.rank.size, self.rank.rank)
    }
}

impl TokenGroups {
    /// The group of step `t` (the cursor's group, without advancing a cursor).
    pub fn group(&self, t: u64) -> Group<Vec<(u64, Item)>> {
        Group {
            step: t,
            rank: self.rank.rank,
            slots: self.local as usize,
            valid_prefix: self.valid(t) as usize,
            selection: self.positions(t).map(|p| (p, self.item(p))).collect(),
        }
    }
}

impl GroupPlan for TokenGroups {
    type Cursor = u64;
    /// Each slot's stream position and sample.
    type Selection = Vec<(u64, Item)>;

    fn next_group(&self, cursor: &mut u64) -> forebay_runtime::Result<Group<Self::Selection>> {
        let g = self.group(*cursor);
        *cursor += 1;
        Ok(g)
    }
}

impl Opened {
    /// The sample at stream position `p`.
    pub fn item(&self, p: u64) -> Item {
        let q = self.steps.sample(p);
        match &self.docs_plan {
            Some(dp) => Item::Bin(dp.sample(q)),
            None => Item::Window(self.plan.window(q)),
        }
    }

    /// The groups of rank `rank`, `local` samples per step.
    pub fn groups(&self, local: u64, rank: forebay_runtime::Rank) -> TokenGroups {
        TokenGroups {
            plan: self.plan.clone(),
            docs_plan: self.docs_plan.clone(),
            steps: self.steps,
            local,
            rank,
        }
    }

    /// Each source's samples per epoch (its first epoch's bins, when packing).
    pub fn per_epoch(&self) -> Vec<u64> {
        self.plans.per_epoch()
    }

    /// The chunks an item reads (sorted).
    pub fn chunks(&self, it: &Item) -> Vec<u64> {
        match (it, &self.docs_plan) {
            (Item::Window(w), _) => vec![w.chunk],
            (Item::Bin(b), Some(dp)) => {
                let mut c: Vec<u64> = b.docs.iter().map(|&d| dp.chunk_of(d)).collect();
                c.dedup();
                c
            }
            (Item::Bin(_), None) => unreachable!("bins come from a packing plan"),
        }
    }

    /// Source `s`'s chunk `c`: its tokens `[first, end)`.
    pub fn chunk_tokens(&self, s: u32, c: u64) -> (u64, u64) {
        match &self.docs_plan {
            Some(dp) => dp.chunk_tokens(s, c),
            None => self.plan.chunk_tokens(s, c),
        }
    }

    /// An item's (number in its epoch or source, first token in the source's stored stream): a window's number
    /// in the source's stream of its epoch, or a bin's in its epoch.
    pub fn place(&self, it: &Item) -> (u64, u64) {
        match (it, &self.docs_plan) {
            (Item::Window(w), _) => (
                w.token / self.plan.config().seq,
                self.plan.stored_token(w.source, w.epoch, w.token),
            ),
            (Item::Bin(b), Some(dp)) => {
                (b.bin, b.docs.first().map_or(0, |&d| dp.doc(b.source, d).0))
            }
            (Item::Bin(_), None) => unreachable!("bins come from a packing plan"),
        }
    }

    /// The reads of source `s`'s chunk `c` in source epoch `e`: its stored token ranges (one, unless the epoch
    /// shuffles documents).
    pub fn chunk_reads(&self, s: u32, e: u64, c: u64) -> u64 {
        if self.docs_plan.is_some() {
            return 1;
        }
        let (lo, hi) = self.plan.chunk_tokens(s, c);
        self.plan.ranges(s, e, lo, hi).len() as u64
    }

    /// Each source's samples in the plan's first `steps` global steps (all ranks; a `Last::Partial` epoch's
    /// padding left out, a `Last::Drop` epoch's dropped samples too).
    pub fn source_samples(&self, steps: u64) -> Vec<u64> {
        let blend = match &self.docs_plan {
            Some(dp) => dp.blend(),
            None => self.plan.blend(),
        };
        let st = self.steps;
        let n = blend.shares().len();
        let mut out = vec![0u64; n];
        let mut add = |a: u64, b: u64| {
            for (s, o) in out.iter_mut().enumerate() {
                *o += blend.count_before(s as u32, b) - blend.count_before(s as u32, a);
            }
        };
        if st.last == Last::Wrap {
            add(0, steps * st.global);
            return out;
        }
        // (every epoch owns whole steps: its plan samples are [e * per_epoch, e * per_epoch + delivered))
        let owned = match st.last {
            Last::Drop => st.per_epoch / st.global,
            _ => st.per_epoch.div_ceil(st.global),
        }
        .max(1);
        let (full, rem) = (steps / owned, steps % owned);
        let whole = (owned * st.global).min(st.per_epoch);
        if full > 0 {
            // (every whole epoch delivers the same samples of the blend's period: add them epoch by epoch, which
            // stays exact when per_epoch is not a multiple of the blend's block)
            for e in 0..full {
                add(e * st.per_epoch, e * st.per_epoch + whole);
            }
        }
        if rem > 0 {
            let a = full * st.per_epoch;
            add(a, a + (rem * st.global).min(st.per_epoch));
        }
        out
    }

    /// The dataset row holding token `token` of source `s`'s stream.
    pub fn row_of(&self, s: u32, token: u64) -> u64 {
        let (shard, _, _) = self.plan.spans(s, token, token + 1)[0];
        self.rows_of[s as usize][shard as usize]
    }
}

/// Open `cfg`'s dataset: its manifest, each source's shards and the plan (no token is read).
pub fn open(cfg: &TokenLaneConfig, rt: &tokio::runtime::Runtime) -> Result<Opened> {
    open_with(cfg, rt, None)
}

/// Open `cfg`'s dataset on the plan `shared` another consumer computed from the same plan configuration (or
/// computed here when `None`): its windows or packing are reused, not computed again.
pub fn open_with(
    cfg: &TokenLaneConfig,
    rt: &tokio::runtime::Runtime,
    shared: Option<Arc<TokenPlans>>,
) -> Result<Opened> {
    if !matches!(cfg.token_bytes, 2 | 4) {
        return Err(Error::Other(format!(
            "token ids of {} bytes: 2 or 4",
            cfg.token_bytes
        )));
    }
    let forebay_runtime::dataset::Dataset {
        transport,
        manifest,
        ..
    } = forebay_runtime::dataset::Dataset::open(
        &cfg.uri,
        cfg.endpoint.as_deref(),
        &cfg.region,
        cfg.manifest.as_ref(),
        rt,
    )?;
    let (objects, locs) = forebay_runtime::rows::manifest_locs(
        &manifest,
        std::slice::from_ref(&cfg.column),
        &cfg.uri,
    )?;
    if locs.len() != cfg.sources.len() {
        return Err(Error::Other(format!(
            "{} rows, {} sources given",
            locs.len(),
            cfg.sources.len()
        )));
    }
    if cfg.packing.is_some() && cfg.fim.is_some() {
        return Err(Error::Other(
            "packing and FIM together: pack the documents, or rewrite them".into(),
        ));
    }
    if cfg.loss_mask && cfg.fim.is_some() {
        return Err(Error::Other(
            "a loss mask and FIM together: FIM moves the ids the mask covers".into(),
        ));
    }
    let plans = match shared {
        Some(p) if p.key == PlanKey::of(cfg) => p,
        Some(_) => {
            return Err(Error::Other(
                "the shared token plan was made for another plan configuration".into(),
            ));
        }
        None => Arc::new(plan_tokens(cfg, &manifest, &locs, &transport, rt)?),
    };
    // (document starts the lane needs and the plan did not: read once, for every consumer of the plan)
    let doc_starts = match plans.doc_starts.get() {
        Some(d) => d.clone(),
        None if cfg.docs.any() || cfg.fim.is_some() => {
            let d = Arc::new(doc_starts(
                cfg,
                &manifest,
                &plans.rows_of,
                &locs,
                &transport,
                rt,
            )?);
            plans.doc_starts.get_or_init(|| d).clone()
        }
        None => Arc::new(vec![Vec::new(); plans.rows_of.len()]),
    };
    let loss_locs = if cfg.loss_mask {
        let has = forebay_manifest::Manifest::open(&manifest)
            .map(|m| m.blob("loss_mask").is_some())
            .unwrap_or(false);
        if has {
            let (_, l) = forebay_runtime::rows::manifest_locs(
                &manifest,
                &["loss_mask".to_string()],
                &cfg.uri,
            )?;
            Some(l)
        } else {
            // (no masks: every target counts, but those of packing's padding and next documents, and with an
            // end-of-document id, those after it)
            None
        }
    } else {
        None
    };
    Ok(Opened {
        plan: plans.plan.clone(),
        transport,
        objects,
        locs,
        rows_of: plans.rows_of.clone(),
        doc_starts,
        loss_locs,
        docs_plan: plans.docs_plan.clone(),
        steps: plans.steps,
        plans,
    })
}

/// Compute `cfg`'s token plan: each source's rows, the windows or packed bins and the steps (document starts are
/// read when the plan packs or shuffles documents).
fn plan_tokens(
    cfg: &TokenLaneConfig,
    manifest: &std::path::Path,
    locs: &Locs,
    transport: &Arc<dyn forebay_io::Transport>,
    rt: &tokio::runtime::Runtime,
) -> Result<TokenPlans> {
    let n_src = cfg.weights.len();
    let mut rows_of: Vec<Vec<u64>> = vec![Vec::new(); n_src];
    for (r, &s) in cfg.sources.iter().enumerate() {
        if s == UNSELECTED {
            continue;
        }
        let s = s as usize;
        if s >= n_src {
            return Err(Error::Other(format!("row {r}: source {s} of {n_src}")));
        }
        rows_of[s].push(r as u64);
    }
    let tb = cfg.token_bytes as u64;
    for (s, rows) in rows_of.iter().enumerate() {
        let tokens: u64 = rows.iter().map(|&r| locs.at(r, 0).2 as u64 / tb).sum();
        if tokens <= cfg.seq {
            return Err(Error::Other(format!(
                "source {s} holds {tokens} tokens: fewer than one window of {} (seq_len + 1)",
                cfg.seq + 1
            )));
        }
    }
    if cfg.shuffle_documents && cfg.packing.is_some() {
        return Err(Error::Other(
            "packing and shuffled documents together: packing sets the documents' order".into(),
        ));
    }
    let doc_starts = if cfg.packing.is_some() || cfg.shuffle_documents {
        Some(doc_starts(cfg, manifest, &rows_of, locs, transport, rt)?)
    } else {
        None
    };
    // Each source's documents' bounds in its stream (0 first, its end last).
    let bounds = || -> Vec<Vec<u64>> {
        rows_of
            .iter()
            .zip(doc_starts.as_deref().unwrap_or_default())
            .map(|(rows, starts)| {
                let total: u64 = rows.iter().map(|&r| locs.at(r, 0).2 as u64 / tb).sum();
                std::iter::once(0)
                    .chain(starts.iter().copied().filter(|&x| x > 0 && x < total))
                    .chain(std::iter::once(total))
                    .collect()
            })
            .collect()
    };
    let plan = TokenPlan::new(TokenConfig {
        sources: rows_of
            .iter()
            .map(|rows| Source {
                shards: rows.iter().map(|&r| locs.at(r, 0).2 as u64 / tb).collect(),
            })
            .collect(),
        weights: cfg.weights.clone(),
        seq: cfg.seq,
        chunk: cfg.chunk_windows(),
        pool: cfg.pool.max(1),
        block: cfg.block.max(n_src as u64),
        seed: cfg.seed,
        ordered: cfg.ordered,
        documents: cfg.shuffle_documents.then(bounds),
    });
    let docs_plan = match cfg.packing {
        None => None,
        Some(_) => Some(DocPlan::new(DocConfig {
            bounds: bounds(),
            weights: cfg.weights.clone(),
            rule: forebay_plan::CostRule::new(
                forebay_plan::Quantity::Tokens,
                (cfg.seq + 1) as f64,
                forebay_plan::Fill::Packed,
                forebay_plan::Oversized::Cut,
            )
            .map_err(Error::Other)?,
            chunk: cfg.chunk.max(1),
            pool: cfg.pool.max(1),
            block: cfg.block.max(n_src as u64),
            seed: cfg.seed,
            ordered: cfg.ordered,
        })),
    };
    let per_epoch: u64 = match &docs_plan {
        Some(dp) => dp.bins().iter().sum(),
        None => plan.windows().iter().sum(),
    };
    let steps = Steps {
        per_epoch,
        global: cfg.batch as u64 * cfg.rank.size,
        last: cfg.last,
    };
    if cfg.last == Last::Drop && per_epoch < steps.global {
        return Err(Error::Other(format!(
            "Last::Drop: an epoch of {per_epoch} samples holds no whole batch of {}",
            steps.global
        )));
    }
    let starts = std::sync::OnceLock::new();
    if let Some(d) = doc_starts {
        let _ = starts.set(Arc::new(d));
    }
    // (phases start at steps: their samples are known once the epoch's are)
    let (plan, docs_plan) = if cfg.phases.is_empty() && cfg.spread == Default::default() {
        (plan, docs_plan)
    } else {
        let phases: Vec<(u64, Vec<f64>)> = std::iter::once((0, cfg.weights.clone()))
            .chain(
                cfg.phases
                    .iter()
                    .map(|(step, w)| (steps.sample(step * steps.global), w.clone())),
            )
            .collect();
        let blend = forebay_plan::blend::Blend::phased(
            &phases,
            cfg.block.max(n_src as u64),
            cfg.spread,
            cfg.seed,
        );
        (
            plan.with_blend(blend.clone()),
            docs_plan.map(|d| d.with_blend(blend)),
        )
    };
    let (plan, docs_plan) = (Arc::new(plan), docs_plan.map(Arc::new));
    Ok(TokenPlans {
        key: PlanKey::of(cfg),
        plan,
        docs_plan,
        rows_of: Arc::new(rows_of),
        doc_starts: starts,
        steps,
    })
}

/// What document packing cuts: a document longer than a sample fills one of its own and is cut to it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cuts {
    /// Documents in the plan's sources.
    pub documents: u64,
    /// Documents longer than a sample, cut to it.
    pub cut: u64,
    /// Cut documents with a counted target past the cut and none before it: their every supervised target is lost.
    pub lost: u64,
}

/// Bytes of a loss mask read at once by [`cuts`].
const CUT_READ: u64 = 1 << 20;

/// The documents a packing plan cuts, and those that lose every supervised target to the cut. Reads the document
/// index and the loss masks of the cut documents only; without masks every target counts, and none is lost.
///
/// A cut document keeps its first `seq + 1` ids, so its targets are its ids `1..=seq`.
pub fn cuts(cfg: &TokenLaneConfig) -> Result<Cuts> {
    if cfg.packing.is_none() {
        return Err(Error::Other("cuts: a packing plan".into()));
    }
    let rt = cfg.tuning.runtime(1)?;
    let cfg = &TokenLaneConfig {
        docs: DocSpec::default(),
        fim: None,
        loss_mask: true,
        ..cfg.clone()
    };
    let o = open(cfg, &rt)?;
    let dp = o.docs_plan.as_ref().expect("a packing plan");
    let cap = dp.config().rule.capacity();
    let sched = Scheduler::new(
        o.transport.clone(),
        forebay_core::Arena::heap(2 * CUT_READ as usize),
        forebay_io::Config::default(),
    );
    // Whether any id of source `s`'s stream in `[first, end)` counts (a row without a mask counts every id).
    let counts = |s: usize, first: u64, end: u64| -> Result<bool> {
        let Some(l) = o.loss_locs.as_ref() else {
            return Ok(true);
        };
        for (shard, off, n) in o.plan.spans(s as u32, first, end) {
            let (obj, base, len) = l.at(o.rows_of[s][shard as usize], 0);
            if len == 0 {
                return Ok(true);
            }
            let mut at = base + off;
            while at < base + off + n {
                let to = (at + CUT_READ).min(base + off + n);
                let r = Read::new(o.objects[obj as usize].clone(), at..to);
                let b = rt
                    .block_on(sched.read(r))
                    .map_err(|e| Error::Read(e.to_string()))?;
                if b.iter().any(|&m| m != 0) {
                    return Ok(true);
                }
                at = to;
            }
        }
        Ok(false)
    };
    let mut out = Cuts::default();
    for (s, bounds) in dp.config().bounds.iter().enumerate() {
        out.documents += bounds.len() as u64 - 1;
        for w in bounds.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b - a <= cap {
                continue;
            }
            out.cut += 1;
            if o.loss_locs.is_some() && !counts(s, a + 1, a + cap)? && counts(s, a + cap, b)? {
                out.lost += 1;
            }
        }
    }
    Ok(out)
}

/// Tokens read at once by [`supervision`].
const SUPERVISION_READ: u64 = 1 << 20;

/// One pass over each source: its targets, and those that count in the loss (`loss_mask`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Supervision {
    /// Targets of the source's samples in one pass: every window's `seq` targets, or (packing) each document's
    /// ids after its first, up to the cut.
    pub targets: u64,
    /// The targets the loss mask counts: the dataset's masks (a row without one counts every id), and with
    /// `docs.eos` on windows, not a target whose input is the end-of-document id.
    pub supervised: u64,
}

/// The targets and supervised targets of one pass over each source, in the stored order. Reads the loss masks, and
/// the ids too when windows mask after `docs.eos`; reads nothing when neither applies.
pub fn supervision(cfg: &TokenLaneConfig) -> Result<Vec<Supervision>> {
    let rt = cfg.tuning.runtime(1)?;
    let eos = if cfg.packing.is_none() {
        cfg.docs.eos
    } else {
        None
    };
    let cfg = &TokenLaneConfig {
        docs: DocSpec::default(),
        fim: None,
        loss_mask: true,
        shuffle_documents: false,
        ..cfg.clone()
    };
    let o = open(cfg, &rt)?;
    let tb = cfg.token_bytes as u64;
    let sched = Scheduler::new(
        o.transport.clone(),
        forebay_core::Arena::heap(2 * (SUPERVISION_READ * tb) as usize),
        forebay_io::Config::default(),
    );
    let read = |obj: u32, a: u64, b: u64| -> Result<Vec<u8>> {
        let r = Read::new(o.objects[obj as usize].clone(), a..b);
        let buf = rt
            .block_on(sched.read(r))
            .map_err(|e| Error::Read(e.to_string()))?;
        Ok(buf.to_vec())
    };
    let mut out = Vec::new();
    for s in 0..o.rows_of.len() as u32 {
        let rows = &o.rows_of[s as usize];
        // The stream's targets: intervals [first, end) of tokens, sorted.
        let intervals: Vec<(u64, u64)> = match &o.docs_plan {
            Some(dp) => {
                let cap = dp.config().rule.capacity();
                dp.config().bounds[s as usize]
                    .windows(2)
                    .map(|w| (w[0] + 1, w[0] + (w[1] - w[0]).min(cap)))
                    .filter(|(a, b)| a < b)
                    .collect()
            }
            None => vec![(1, o.plan.windows()[s as usize] * cfg.seq + 1)],
        };
        let targets: u64 = intervals.iter().map(|(a, b)| b - a).sum();
        if o.loss_locs.is_none() && eos.is_none() {
            out.push(Supervision {
                targets,
                supervised: targets,
            });
            continue;
        }
        let (lo, hi) = (intervals[0].0, intervals.last().unwrap().1);
        let mut supervised = 0u64;
        let mut k = 0usize;
        let mut x = lo;
        while x < hi {
            let y = (x + SUPERVISION_READ).min(hi);
            // The masks of tokens [x, y) (1 where a row has none), and with eos the ids of [x - 1, y).
            let mut mask: Vec<u8> = Vec::with_capacity((y - x) as usize);
            for (shard, off, n) in o.plan.spans(s, x, y) {
                match o.loss_locs.as_ref().map(|l| l.at(rows[shard as usize], 0)) {
                    Some((obj, base, len)) if len > 0 => {
                        mask.extend(read(obj, base + off, base + off + n)?)
                    }
                    _ => mask.resize(mask.len() + n as usize, 1),
                }
            }
            let ids: Vec<i32> = match eos {
                None => Vec::new(),
                Some(_) => {
                    let mut v = vec![0i32; (y - x + 1) as usize];
                    let mut at = 0usize;
                    for (shard, off, n) in o.plan.spans(s, x - 1, y) {
                        let (obj, base, _) = o.locs.at(rows[shard as usize], 0);
                        let b = read(obj, base + off * tb, base + (off + n) * tb)?;
                        ids_into(&mut v[at..at + n as usize], &b, tb as usize);
                        at += n as usize;
                    }
                    v
                }
            };
            // (the intervals that meet [x, y))
            while k < intervals.len() && intervals[k].1 <= x {
                k += 1;
            }
            let mut j = k;
            while j < intervals.len() && intervals[j].0 < y {
                let (a, b) = (intervals[j].0.max(x), intervals[j].1.min(y));
                for t in a..b {
                    let i = (t - x) as usize;
                    if mask[i] != 0 && eos.is_none_or(|e| ids[i] != e) {
                        supervised += 1;
                    }
                }
                j += 1;
            }
            x = y;
        }
        out.push(Supervision {
            targets,
            supervised,
        });
    }
    Ok(out)
}

/// The token lane's read arena.
const READ_ARENA: usize = 256 << 20;

/// The staging regions of a token lane: the steps assembled ahead (`lookahead`), plus the ones uploading.
fn staging_regions(cfg: &TokenLaneConfig) -> usize {
    cfg.lookahead.max(1) + 2
}

/// What a token lane holds while it runs (see forebay_runtime::footprint).
pub fn footprint(cfg: &TokenLaneConfig) -> Vec<forebay_runtime::footprint::Use> {
    use forebay_runtime::footprint::{Place, Use, staging_place};
    let gpu = cfg.device != Device::Cpu;
    let batch = Layout::of(cfg).bytes as u64;
    vec![
        Use::new(
            "read arena",
            staging_place(gpu),
            READ_ARENA as u64,
            true,
            "fixed",
        ),
        Use::new(
            "staging regions",
            staging_place(gpu),
            staging_regions(cfg) as u64 * batch,
            true,
            "loader.lookahead",
        ),
        if gpu {
            Use::new(
                "output batches",
                Place::Gpu,
                batch * cfg.max_batches_out as u64,
                false,
                "loader.max_batches_out",
            )
        } else {
            Use::new(
                "output batches",
                Place::Host,
                batch * (cfg.max_batches_out as u64 + 2),
                true,
                "loader.max_batches_out",
            )
        },
    ]
}

/// What a token lane will deliver, without reading tokens: its epochs and each position's window.
pub struct TokenPlanner {
    pub opened: Opened,
    pub batch: u64,
    pub rank: forebay_runtime::Rank,
    pub token_bytes: u64,
    /// Each step's samples: the groups the lane's worker plans.
    pub groups: TokenGroups,
}

impl TokenPlanner {
    pub fn new(cfg: &TokenLaneConfig) -> Result<Self> {
        Self::new_with(cfg, None)
    }

    /// The planner of `cfg` on the plan `shared` (see [`open_with`]).
    pub fn new_with(cfg: &TokenLaneConfig, shared: Option<Arc<TokenPlans>>) -> Result<Self> {
        let rt = cfg.tuning.runtime(1)?;
        // (positions and windows only: no document arrays)
        let cfg = &TokenLaneConfig {
            docs: DocSpec::default(),
            fim: None,
            loss_mask: false,
            ..cfg.clone()
        };
        let opened = open_with(cfg, &rt, shared)?;
        Ok(TokenPlanner {
            groups: opened.groups(cfg.batch as u64, cfg.rank),
            opened,
            batch: cfg.batch as u64,
            rank: cfg.rank,
            token_bytes: cfg.token_bytes as u64,
        })
    }

    /// Windows of one natural epoch: every source's windows once.
    pub fn len(&self) -> u64 {
        self.opened.per_epoch().iter().sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn global_batch(&self) -> u64 {
        self.batch * self.rank.size
    }

    /// The first step of epoch `e` ([`Steps::epoch_first_step`]).
    pub fn epoch_first_step(&self, e: u64) -> u64 {
        self.opened.steps.epoch_first_step(e)
    }

    /// The samples a training epoch delivers over every rank ([`Steps::epoch_samples`]): the same in every epoch,
    /// fixed by the first pass (a packing plan's first packing).
    pub fn epoch_samples(&self) -> u64 {
        self.opened.steps.epoch_samples()
    }

    /// Real samples of this rank in step `t` ([`Steps::valid`]).
    pub fn valid(&self, t: u64) -> u64 {
        self.groups.valid(t)
    }

    /// This rank's positions of step `t`.
    pub fn positions(&self, t: u64) -> std::ops::Range<u64> {
        self.groups.positions(t)
    }
}

pub struct TokenLane {
    cfg: TokenLaneConfig,
    rx: Receiver<Result<Staged>>,
    /// Staging regions back to the worker.
    free_tx: SyncSender<Arc<PinnedRegion>>,
    host: Option<HostFree>,
    cuda: Option<Cuda>,
    waiting: Waiting,
    /// Shared with whoever may close the lane (see [`Stop`]).
    stop: Stop,
    /// `finish` has run.
    finished: bool,
    worker: Option<std::thread::JoinHandle<()>>,
    plan: Arc<TokenPlan>,
    sched: Scheduler,
    held: Arc<Held>,
}

/// A token source ready to start: options checked, the dataset opened, the plan made.
pub struct PreparedTokens {
    cfg: TokenLaneConfig,
    rt: tokio::runtime::Runtime,
    opened: Opened,
    groups: TokenGroups,
}

impl PreparedTokens {
    pub fn new(cfg: TokenLaneConfig) -> Result<Self> {
        Self::new_with(cfg, None)
    }

    /// The source of `cfg` on the plan `shared` (see [`open_with`]).
    pub fn new_with(cfg: TokenLaneConfig, shared: Option<Arc<TokenPlans>>) -> Result<Self> {
        let rt = cfg.tuning.runtime(4)?;
        let opened = open_with(&cfg, &rt, shared)?;
        let groups = opened.groups(cfg.batch as u64, cfg.rank);
        Ok(PreparedTokens {
            cfg,
            rt,
            opened,
            groups,
        })
    }

    /// The plan the source reads.
    pub fn plans(&self) -> Arc<TokenPlans> {
        self.opened.plans.clone()
    }

    /// The source's groups from its start step.
    pub fn feed(&self) -> PlanFeed<TokenGroups> {
        PlanFeed::new(self.groups.clone(), self.cfg.start_step)
    }
}

/// What a worker holds between steps: its chunks and their bytes.
#[derive(Default)]
struct Held {
    chunks: AtomicU64,
    bytes: AtomicU64,
}

/// The worker plans the steps ahead from the feed at its fill loop (deduplicating chunk reads by source, epoch and
/// chunk), on its own runtime between reads, so the feed must be ready (it never waits).
impl<F> Start<F> for PreparedTokens
where
    F: ReadyFeed<Selection = Vec<(u64, Item)>> + Send + 'static,
    F::Error: std::fmt::Display,
{
    type Running = TokenLane;

    fn start(self, feed: F) -> Result<TokenLane> {
        let PreparedTokens {
            cfg,
            rt,
            opened,
            groups: _,
        } = self;
        let Opened {
            plan,
            transport,
            objects,
            locs,
            rows_of,
            doc_starts,
            loss_locs,
            docs_plan,
            steps: _,
            plans: _,
        } = opened;
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        let layout = Layout::of(&cfg);
        let arena = match &ctx {
            Some(c) => forebay_gpu::pinned::local_pinned_arena(c, READ_ARENA)?,
            None => forebay_core::Arena::heap(READ_ARENA),
        };
        let io_cfg = cfg.tuning.io(forebay_io::Config {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            // (a step's reads go out from one task and mostly small: those the page cache holds complete inline)
            inline_first: true,
            ..Default::default()
        });
        let sched = Scheduler::new(transport, arena, io_cfg);
        // Staging regions: the steps assembled ahead, plus the ones uploading.
        let regions = staging_regions(&cfg);
        let (free_tx, free_rx) = sync_channel::<Arc<PinnedRegion>>(regions);
        for _ in 0..regions {
            free_tx
                .send(Arc::new(PinnedRegion::new(ctx.as_ref(), layout.bytes)?))
                .map_err(|e| Error::Other(e.to_string()))?;
        }
        let waiting = Waiting::default();
        let cuda = match &ctx {
            Some(ctx) => Some(Cuda {
                ctx: ctx.clone(),
                stream: ctx.new_stream()?,
                pools: Arc::new(Pools::new(ctx, &layout, cfg.max_batches_out, &waiting)),
                inflight: VecDeque::new(),
            }),
            None => None,
        };
        let host = match cuda {
            None => Some(HostFree::new(
                cfg.max_batches_out + 2,
                layout.bytes,
                &waiting,
            )),
            Some(_) => None,
        };
        let (tx, rx) = sync_channel::<Result<Staged>>(cfg.lookahead.max(1));
        // A closer wakes the waits for output buffers (the consumer's wait for a batch and the worker's for a
        // staging region poll the flag).
        let stop = Stop::new();
        {
            let host = host.clone();
            let pools = cuda.as_ref().map(|c| c.pools.clone());
            stop.on_stop(move || {
                if let Some(h) = &host {
                    h.close();
                }
                if let Some(p) = &pools {
                    p.close();
                }
            });
        }
        let held = Arc::new(Held::default());
        let w = Worker {
            feed,
            held: held.clone(),
            cfg: cfg.clone(),
            plan: plan.clone(),
            sched: sched.clone(),
            objects: Arc::new(objects),
            locs: Arc::new(locs),
            rows_of,
            doc_starts,
            loss_locs: Arc::new(loss_locs),
            docs_plan,
            free_rx,
            tx,
            stop: stop.clone(),
        };
        let worker = std::thread::Builder::new()
            .name("forebay-tokens".into())
            .spawn(move || rt.block_on(w.run()))?;
        log::debug!(
            "token engine started at step {} on {:?}, {} samples a step on this rank",
            cfg.start_step,
            cfg.device,
            cfg.batch
        );
        Ok(TokenLane {
            cfg,
            rx,
            free_tx,
            host,
            cuda,
            waiting,
            stop,
            finished: false,
            worker: Some(worker),
            plan,
            sched,
            held,
        })
    }
}

impl TokenLane {
    /// The chunks the worker holds and their bytes, after the step it last assembled.
    pub fn held(&self) -> (u64, u64) {
        (
            self.held.chunks.load(Ordering::Relaxed),
            self.held.bytes.load(Ordering::Relaxed),
        )
    }

    pub fn plan(&self) -> &TokenPlan {
        &self.plan
    }

    /// The IO scheduler's summary.
    pub fn io_stats(&self) -> String {
        self.sched.stats().to_string()
    }

    /// Staging regions whose uploads have finished go back to the worker.
    fn retire(&mut self) {
        let Some(cu) = self.cuda.as_mut() else {
            return;
        };
        while cu.inflight.front().is_some_and(|(e, _)| e.is_complete()) {
            let (_, r) = cu.inflight.pop_front().unwrap();
            let _ = self.free_tx.send(r);
        }
    }

    /// The next step's batch.
    fn deliver(&mut self) -> Result<TokenBatch> {
        let _waiting = self.waiting.enter();
        let mut stalled = Wait::default();
        let st = loop {
            // (in the wait: with every region uploading, the worker has none to make this batch in)
            self.retire();
            match self.rx.recv_timeout(std::time::Duration::from_millis(5)) {
                Ok(r) => break r?,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if self.stop.is_stopped() {
                        return Err(Error::Other("token engine stopped".into()));
                    }
                    stalled.check(|| "the next step's tokens".into());
                }
                Err(_) => return Err(Error::Other("token engine stopped".into())),
            }
        };
        let (b, seq) = (self.cfg.batch as i64, self.cfg.seq as i64);
        let l = Layout::of(&self.cfg);
        let companions = [
            (l.loss, DType::F32, vec![b, seq]),
            (l.seg, DType::I32, vec![b, seq]),
            (l.pos, DType::I32, vec![b, seq]),
            (l.cu, DType::I32, vec![st.cu as i64]),
        ];
        let (shape, dtype) = (vec![b, seq + 1], self.cfg.id_dtype());
        let (tokens, companions) = match (&mut self.cuda, &self.host) {
            (Some(cu), _) => {
                cu.ctx.bind_to_thread()?;
                let ready = Arc::new(cu.ctx.new_event(None)?);
                let copy = |pool: &BufferPool, at: usize, shape: Vec<i64>, dtype: DType| {
                    let out = pool.get(&cu.stream)?;
                    let bytes = shape.iter().product::<i64>() as usize * dtype.size();
                    // SAFETY: the worker is done with the region, which holds these bytes at `at` and stays alive
                    // (inflight) until the copies' event completes; the pool's buffers hold the largest `shape`.
                    unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            out.device_ptr(&cu.stream).0,
                            st.region.as_ptr().add(at) as *const std::ffi::c_void,
                            bytes,
                            cu.stream.cu_stream(),
                        )
                    }
                    .result()?;
                    Ok::<_, Error>(BatchTensor::Cuda(DeviceTensor::new(
                        out,
                        pool.clone(),
                        cu.stream.clone(),
                        shape,
                        dtype,
                        ready.clone(),
                        cu.ctx.ordinal() as i32,
                    )))
                };
                let tokens = copy(&cu.pools.ids, 0, shape, dtype)?;
                let mut made = [const { None }; 4];
                for ((m, pool), (at, dtype, shape)) in
                    made.iter_mut().zip(&cu.pools.companions).zip(companions)
                {
                    if let (Some(pool), Some(at)) = (pool, at) {
                        *m = Some(copy(pool, at, shape, dtype)?);
                    }
                }
                ready.record(&cu.stream)?;
                let done = cu.ctx.new_event(None)?;
                done.record(&cu.stream)?;
                cu.inflight.push_back((done, st.region.clone()));
                (tokens, made)
            }
            (None, Some(free)) => {
                let out = free.take()?;
                // (`cu_seqlens` is last, and filled as far as it goes)
                let bytes = l.cu.map_or(l.bytes, |at| at + st.cu * 4);
                // SAFETY: both regions hold a batch's layout; the output is ours alone until handed out.
                unsafe {
                    std::ptr::copy_nonoverlapping(st.region.as_ptr(), out.as_ptr(), bytes);
                }
                let _ = self.free_tx.send(st.region.clone());
                let tokens = HostTensor::lane(out, 0, free, shape, dtype)?;
                let mut made = [const { None }; 4];
                for (m, (at, dtype, shape)) in made.iter_mut().zip(companions) {
                    if let Some(at) = at {
                        *m = Some(BatchTensor::Host(tokens.view(at, shape, dtype)?));
                    }
                }
                (BatchTensor::Host(tokens), made)
            }
            (None, None) => unreachable!("an output on the host or the GPU"),
        };
        let [loss_mask, segment_ids, position_ids, cu_seqlens] = companions;
        Ok(TokenBatch {
            step: st.step,
            valid: st.valid,
            tokens,
            positions: st.positions,
            sources: st.sources,
            windows: st.windows,
            epochs: st.epochs,
            rows: st.rows,
            cu_seqlens,
            max_seqlen: st.max_seqlen,
            segment_ids,
            position_ids,
            loss_mask,
            supervised: st.supervised,
            failures: st.failures,
            zeroed: st.zeroed,
        })
    }
}

impl forebay_source::Batch for TokenBatch {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid
    }
}

impl Engine for TokenLane {
    type Batch = TokenBatch;
    type Error = Error;

    fn next_batch(&mut self) -> Result<TokenBatch> {
        if self.finished {
            return Err(Error::Other("token engine finished".into()));
        }
        self.deliver()
    }

    fn finish(&mut self) -> Result<()> {
        if std::mem::replace(&mut self.finished, true) {
            return Ok(());
        }
        self.stop.stop();
        // (unblock a worker waiting for a send)
        while self.rx.try_recv().is_ok() {}
        let mut late = None;
        if let Some(w) = self.worker.take()
            && w.join().is_err()
        {
            late = Some(Error::Other(
                "token engine: the worker thread panicked".into(),
            ));
        }
        // (the delivered batches' uploads: a failure surfaces here, after the last batch)
        if let Some(cu) = &self.cuda
            && let Err(e) = cu.stream.synchronize()
        {
            late.get_or_insert(e.into());
        }
        late.map_or(Ok(()), Err)
    }

    fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }
}

impl Drop for TokenLane {
    fn drop(&mut self) {
        log::debug!("token engine stopped");
        let _ = self.finish();
    }
}

/// Token ids (`tb` bytes each, little-endian) into `row` as int32.
fn ids_into(row: &mut [i32], src: &[u8], tb: usize) {
    if tb == 4 {
        for (o, b) in row.iter_mut().zip(src.as_chunks::<4>().0) {
            *o = i32::from_le_bytes(*b);
        }
    } else {
        for (o, b) in row.iter_mut().zip(src.as_chunks::<2>().0) {
            *o = u16::from_le_bytes(*b) as i32;
        }
    }
}

/// A batch's boundaries and loss mask, gathered sample by sample.
struct Shaped<'a> {
    docs: &'a DocSpec,
    seq: usize,
    cu: Vec<i32>,
    max_seqlen: i32,
    seg: Vec<i32>,
    pos: Vec<i32>,
    loss: Vec<f32>,
}

impl<'a> Shaped<'a> {
    fn new(batch: usize, seq: usize, docs: &'a DocSpec, loss: bool) -> Self {
        let n = |on: bool| if on { batch * seq } else { 0 };
        Shaped {
            docs,
            seq,
            cu: Vec::new(),
            max_seqlen: 0,
            seg: Vec::with_capacity(n(docs.segment_ids)),
            pos: Vec::with_capacity(n(docs.position_ids)),
            loss: Vec::with_capacity(n(loss)),
        }
    }

    /// Sample `slot`'s segment starts (over its `seq + 1` ids, 0 first) and targets' loss mask. The boundaries leave
    /// out padding (not `real`).
    fn push(&mut self, slot: usize, real: bool, starts: Vec<usize>, mask: Vec<f32>) {
        self.loss.extend(mask);
        if !self.docs.any() {
            return;
        }
        let seq = self.seq;
        let starts: Vec<usize> = starts.into_iter().filter(|&x| x < seq).collect();
        let base = (slot * seq) as i32;
        for (k, &a) in starts.iter().enumerate() {
            let b = starts.get(k + 1).copied().unwrap_or(seq);
            if self.docs.cu_seqlens && real {
                self.cu.push(base + a as i32);
                self.max_seqlen = self.max_seqlen.max((b - a) as i32);
            }
            if self.docs.segment_ids {
                self.seg.extend(std::iter::repeat_n(k as i32, b - a));
            }
            if self.docs.position_ids {
                self.pos.extend(0..(b - a) as i32);
            }
        }
    }

    /// End the boundaries after the `valid` real samples, and put everything in the region at `base`.
    ///
    /// # Safety
    /// `base` holds a batch's layout, `l`, and is the caller's alone.
    unsafe fn finish(&mut self, valid: usize, l: &Layout, base: *mut u8) {
        /// # Safety
        /// `base + at` holds `v`'s bytes.
        unsafe fn put<T: Copy>(base: *mut u8, at: Option<usize>, v: &[T]) {
            if let Some(at) = at {
                // SAFETY: the caller's.
                unsafe {
                    std::ptr::copy_nonoverlapping(v.as_ptr().cast(), base.add(at), size_of_val(v));
                }
            }
        }
        if self.docs.cu_seqlens {
            self.cu.push((valid * self.seq) as i32);
        }
        // SAFETY: each has at most its place's length: a value per input, and one more boundary.
        unsafe {
            put(base, l.loss, &self.loss);
            put(base, l.seg, &self.seg);
            put(base, l.pos, &self.pos);
            put(base, l.cu, &self.cu);
        }
    }
}

struct Worker<F> {
    /// Each step's samples.
    feed: F,
    held: Arc<Held>,
    docs_plan: Option<Arc<DocPlan>>,
    doc_starts: Arc<Vec<Vec<u64>>>,
    loss_locs: Arc<Option<Locs>>,
    cfg: TokenLaneConfig,
    plan: Arc<TokenPlan>,
    sched: Scheduler,
    objects: Arc<Vec<Arc<str>>>,
    locs: Arc<Locs>,
    rows_of: Arc<Vec<Vec<u64>>>,
    free_rx: Receiver<Arc<PinnedRegion>>,
    tx: SyncSender<Result<Staged>>,
    stop: Stop,
}

type ChunkKey = (u32, u64, u64);

/// How long a chunk is kept: `left` uses (documents of a packing plan's chunk not yet packed here), and `end`, the
/// source-stream index where its pool ends.
#[derive(Debug, Clone, Copy)]
struct Keep {
    left: u64,
    end: u64,
}

/// The chunks a worker holds.
type Chunks = FastMap<ChunkKey, (Arc<Chunk>, Keep)>;

/// The reads of one chunk, in a [`ChunkGroup`]: its ids' spans, and (with a loss mask) its mask's spans.
struct ChunkReads {
    first: u64,
    /// The chunk's bytes.
    len: usize,
    ids: Vec<Read>,
    masks: Vec<Read>,
    /// Each span's mask: a read of `masks` (in order), or the span's length for a row without a mask (every id
    /// counts).
    loss: Vec<std::result::Result<(), u64>>,
}

/// The reads of `reads`, in order.
async fn read_all(
    sched: &Scheduler,
    mut reads: Vec<Read>,
) -> std::result::Result<Vec<forebay_core::arena::Buf>, forebay_io::Error> {
    match reads.len() {
        0 => Ok(Vec::new()),
        1 => Ok(vec![sched.read(reads.pop().unwrap()).await?]),
        _ => futures::future::join_all(reads.into_iter().map(|r| sched.read(r)))
            .await
            .into_iter()
            .collect(),
    }
}

impl ChunkReads {
    /// Read the chunk. Its reads' buffers are released as soon as its bytes are copied out, so a group's finished
    /// chunks never hold the read arena while its other chunks wait for it.
    async fn read(self, sched: &Scheduler) -> Arc<Chunk> {
        let first = self.first;
        Arc::new(self.bytes(sched).await.unwrap_or_else(|e| Chunk {
            first,
            bytes: Vec::new(),
            loss: Vec::new(),
            failed: Some(e.into()),
        }))
    }

    async fn bytes(self, sched: &Scheduler) -> std::result::Result<Chunk, forebay_io::Error> {
        let (ids, masks) = if self.masks.is_empty() {
            (read_all(sched, self.ids).await?, Vec::new())
        } else {
            let (i, m) =
                futures::future::join(read_all(sched, self.ids), read_all(sched, self.masks)).await;
            (i?, m?)
        };
        let mut bytes = Vec::with_capacity(self.len);
        for p in &ids {
            bytes.extend_from_slice(p);
        }
        let mut mask = Vec::new();
        let mut masks = masks.iter();
        for l in &self.loss {
            match l {
                Ok(()) => mask.extend_from_slice(masks.next().expect("a read per masked span")),
                Err(n) => mask.resize(mask.len() + *n as usize, 1),
            }
        }
        Ok(Chunk {
            first: self.first,
            bytes,
            loss: mask,
            failed: None,
        })
    }
}

/// The chunks one step is first to need, read by one task: their reads go out together, and the step waits for
/// the task. Each chunk comes with how long it is kept.
struct ChunkGroup {
    keys: Vec<(ChunkKey, Keep)>,
    task: tokio::task::JoinHandle<Vec<Arc<Chunk>>>,
}

/// A planned step: its items and the group of chunks it is first to need.
struct Planned<H> {
    step: u64,
    /// The step's group: each slot's stream position and sample.
    group: H,
    /// Its real samples, a prefix of `items` (the rest is a Partial epoch's padding: never read).
    valid: usize,
    reads: Option<ChunkGroup>,
}

/// The most steps a worker plans ahead of the one it assembles.
const MAX_AHEAD: usize = 4096;

impl<F> Worker<F>
where
    F: ReadyFeed<Selection = Vec<(u64, Item)>>,
    F::Error: std::fmt::Display,
{
    /// The chunks an item reads (sorted).
    fn item_chunks(&self, it: &Item) -> Vec<u64> {
        match (it, &self.docs_plan) {
            (Item::Window(w), _) => vec![w.chunk],
            (Item::Bin(b), Some(dp)) => {
                let mut c: Vec<u64> = b.docs.iter().map(|&d| dp.chunk_of(d)).collect();
                c.dedup();
                c
            }
            (Item::Bin(_), None) => unreachable!("bins come from a packing plan"),
        }
    }

    /// How long a chunk is kept: until its pool ends (the source-stream index past every sample that reads it), and
    /// in a packing plan until its documents are used (each is read by one bin; with several ranks some go to the
    /// others' bins, and the pool's end drops the chunk).
    fn keep(&self, it: &Item, s: u32, c: u64) -> Keep {
        match (it, &self.docs_plan) {
            (Item::Window(w), _) => Keep {
                left: u64::MAX,
                end: w.pool_end,
            },
            (Item::Bin(b), Some(dp)) => {
                let n = dp.config().bounds[s as usize].len() as u64 - 1;
                Keep {
                    left: dp.config().chunk.min(n - c * dp.config().chunk),
                    end: b.pool_end,
                }
            }
            (Item::Bin(_), None) => unreachable!("bins come from a packing plan"),
        }
    }

    /// Read the chunks `wanted` (source, epoch, chunk; with how long each is kept) in one task: each chunk's token
    /// range, span by span across shards. The task starts all the reads, and each chunk is complete when its own
    /// reads are.
    fn read_group(&self, wanted: Vec<(ChunkKey, Keep)>) -> ChunkGroup {
        let tb = self.cfg.token_bytes as u64;
        let chunks: Vec<ChunkReads> = wanted
            .iter()
            .map(|&((s, e, c), _)| {
                let (first, end) = match &self.docs_plan {
                    Some(dp) => dp.chunk_tokens(s, c),
                    None => self.plan.chunk_tokens(s, c),
                };
                // (the stored ranges of the chunk's tokens: one, unless the epoch shuffles documents)
                let spans: Vec<_> = if self.docs_plan.is_some() {
                    self.plan.spans(s, first, end)
                } else {
                    self.plan
                        .ranges(s, e, first, end)
                        .into_iter()
                        .flat_map(|(a, b)| self.plan.spans(s, a, b))
                        .collect()
                };
                let rows = &self.rows_of[s as usize];
                let ids = spans
                    .iter()
                    .map(|&(shard, off, n)| {
                        let (o, base, _) = self.locs.at(rows[shard as usize], 0);
                        let start = base + off * tb;
                        Read::new(self.objects[o as usize].clone(), start..start + n * tb)
                    })
                    .collect();
                // The loss mask's spans: one byte per id, or none (every id counts) for a row without a mask.
                let mut masks = Vec::new();
                let loss = match self.loss_locs.as_ref() {
                    None => Vec::new(),
                    Some(l) => spans
                        .iter()
                        .map(|&(shard, off, n)| {
                            let (o, base, len) = l.at(rows[shard as usize], 0);
                            if len == 0 {
                                Err(n)
                            } else {
                                masks.push(Read::new(
                                    self.objects[o as usize].clone(),
                                    base + off..base + off + n,
                                ));
                                Ok(())
                            }
                        })
                        .collect(),
                };
                ChunkReads {
                    first,
                    len: ((end - first) * tb) as usize,
                    ids,
                    masks,
                    loss,
                }
            })
            .collect();
        let sched = self.sched.clone();
        let task = tokio::spawn(async move {
            futures::future::join_all(chunks.into_iter().map(|c| c.read(&sched))).await
        });
        ChunkGroup { keys: wanted, task }
    }

    async fn run(mut self) {
        // (keyed by source, epoch and chunk: a chunk number is another pool's in the next epoch)
        let mut chunks = Chunks::default();
        // The chunks planned and not yet awaited.
        let mut pending: FastSet<ChunkKey> = FastSet::default();
        let mut ahead: VecDeque<Planned<F::Handle>> = VecDeque::new();
        let t1 = self.cfg.seq as usize + 1;
        let layout = Layout::of(&self.cfg);
        // Chunks read or held at most: a pool per source and two rounds of reads (the scheduler runs `io_limit` at
        // once), so a new pool's chunks are read before its first step needs them.
        let budget =
            self.cfg.pool.min(1 << 12) as usize * self.rows_of.len() + 2 * self.cfg.io_limit;
        // The feed's error, sent after the steps planned before it.
        let mut feed_err: Option<Error> = None;
        while !self.stop.is_stopped() {
            // Plan the steps ahead and start their chunks' reads: at least `lookahead` steps, and further within
            // the budget.
            while feed_err.is_none() {
                let more = ahead.len() <= self.cfg.lookahead
                    || (pending.len() + chunks.len() < budget && ahead.len() < MAX_AHEAD);
                if !more {
                    break;
                }
                let h = match self.feed.take_group() {
                    Ok(h) => h,
                    Err(e) => {
                        feed_err = Some(Error::Other(e.to_string()));
                        break;
                    }
                };
                let g: &Group<Vec<(u64, Item)>> = h.borrow();
                let (step, valid) = (g.step, g.valid_prefix);
                let mut wanted: Vec<(ChunkKey, Keep)> = Vec::new();
                for (_, it) in &g.selection[..valid] {
                    for c in self.item_chunks(it) {
                        let k = (it.source(), it.epoch(), c);
                        if !chunks.contains_key(&k) && pending.insert(k) {
                            wanted.push((k, self.keep(it, it.source(), c)));
                        }
                    }
                }
                let reads = (!wanted.is_empty()).then(|| self.read_group(wanted));
                ahead.push_back(Planned {
                    step,
                    group: h,
                    valid,
                    reads,
                });
            }
            let Some(Planned {
                step: t,
                group,
                valid,
                reads,
            }) = ahead.pop_front()
            else {
                if let Some(e) = feed_err.take() {
                    let _ = self.tx.send(Err(e));
                }
                return;
            };
            let items: &Vec<(u64, Item)> = &group.borrow().selection;
            // This step's new chunks, waited for.
            if let Some(g) = reads {
                match g.task.await {
                    Ok(read) => {
                        for ((k, keep), ch) in g.keys.into_iter().zip(read) {
                            pending.remove(&k);
                            chunks.insert(k, (ch, keep));
                        }
                    }
                    Err(e) => {
                        let _ = self.tx.send(Err(Error::Other(e.to_string())));
                        return;
                    }
                }
            }
            let mut failed = vec![false; items.len()];
            for ((_, it), f) in items[..valid].iter().zip(&mut failed) {
                if let Some(why) = self.why_failed(it, &chunks) {
                    *f = true;
                    self.cfg.failure_log.record(t, self.row_of(it), why);
                }
            }
            let failures = example::failed_examples(&failed, valid);
            let settled = example::settle(&failed, valid, self.cfg.failures, "tokens", t);
            let (src, zeroed) = match settled {
                Ok(Resolution::Substituted(src)) => (Some(src), Vec::new()),
                Ok(Resolution::Zeroed) => (None, (0..valid).filter(|&i| failed[i]).collect()),
                Ok(_) => (None, Vec::new()),
                Err(e) => {
                    let _ = self.tx.send(Err(e.into()));
                    return;
                }
            };
            let region = loop {
                if self.stop.is_stopped() {
                    return;
                }
                match self
                    .free_rx
                    .recv_timeout(std::time::Duration::from_millis(20))
                {
                    Ok(r) => break r,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(_) => return,
                }
            };
            let docs = &self.cfg.docs;
            let seq = t1 - 1;
            let mut out = Shaped::new(items.len(), seq, docs, self.cfg.loss_mask);
            // With int64 ids a row is made as int32 in `narrow` (in cache) and widened into the region as it is done:
            // one forward pass per row, rather than widening the whole batch in place afterwards.
            let mut narrow = if self.cfg.int64 {
                vec![0i32; t1]
            } else {
                Vec::new()
            };
            let mut shaped = Vec::with_capacity(items.len());
            for (slot, (p, it)) in items.iter().enumerate() {
                let row: &mut [i32] = if self.cfg.int64 {
                    &mut narrow
                } else {
                    // SAFETY: the region holds batch * t1 int32 (id_bytes), ours until sent; slot < batch.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            (region.as_ptr() as *mut i32).add(slot * t1),
                            t1,
                        )
                    }
                };
                let (starts, mask) = match it {
                    // (padding, and a sample that failed: zeros, one segment, no target counts)
                    _ if slot >= valid || failed[slot] => {
                        if let (true, Item::Bin(b)) = (slot < valid, it) {
                            self.pass_over(b, &mut chunks);
                        }
                        row.fill(0);
                        let mask = if self.cfg.loss_mask {
                            vec![0.0; seq]
                        } else {
                            Vec::new()
                        };
                        (vec![0], mask)
                    }
                    Item::Window(w) => self.window_into(row, *p, w, &chunks),
                    Item::Bin(b) => self.bin_into(row, b, &mut chunks),
                };
                if self.cfg.int64 {
                    // SAFETY: the region holds batch * t1 int64 (id_bytes), ours until sent; slot < batch.
                    let wide = unsafe {
                        std::slice::from_raw_parts_mut(
                            (region.as_ptr() as *mut i64).add(slot * t1),
                            t1,
                        )
                    };
                    for (w, &n) in wide.iter_mut().zip(narrow.iter()) {
                        *w = i64::from(n);
                    }
                }
                shaped.push((starts, mask));
            }
            if let Some(src) = &src {
                let bytes = t1 * self.cfg.id_bytes();
                for (slot, &from) in src.iter().enumerate().filter(|&(i, &from)| i != from) {
                    // SAFETY: two rows of the region's batch, ours until sent.
                    unsafe {
                        let base = region.as_ptr();
                        std::ptr::copy_nonoverlapping(
                            base.add(from * bytes),
                            base.add(slot * bytes),
                            bytes,
                        );
                    }
                    shaped[slot] = shaped[from].clone();
                }
            }
            for (slot, (starts, mask)) in shaped.into_iter().enumerate() {
                out.push(slot, slot < valid, starts, mask);
            }
            // SAFETY: the region holds a batch's layout, ours until sent.
            unsafe { out.finish(valid, &layout, region.as_ptr()) };
            let supervised = match self.cfg.loss_mask {
                true => out.loss.chunks_exact(seq),
                false => [].chunks_exact(seq),
            };
            // Chunks whose pool this rank's stream has passed: its later samples of the source are past every sample
            // that reads them. (Packing plans also drop a chunk once its documents are used, in bin_into.)
            let reached: HashMap<u32, u64> =
                items[..valid]
                    .iter()
                    .fold(HashMap::new(), |mut m, (_, it)| {
                        let e = m.entry(it.source()).or_insert(0);
                        *e = (*e).max(it.index());
                        m
                    });
            chunks.retain(|(s, _, _), (_, k)| reached.get(s).is_none_or(|&i| i + 1 < k.end));
            self.held
                .chunks
                .store(chunks.len() as u64, Ordering::Relaxed);
            self.held.bytes.store(
                chunks.values().map(|(c, _)| c.bytes.len() as u64).sum(),
                Ordering::Relaxed,
            );
            // (a replaced sample is its substitute in everything that describes it)
            let items: Vec<&(u64, Item)> = match &src {
                Some(src) => src.iter().map(|&i| &items[i]).collect(),
                None => items.iter().collect(),
            };
            let staged = Staged {
                step: t,
                valid,
                region,
                positions: items.iter().map(|(p, _)| *p).collect(),
                sources: items.iter().map(|(_, it)| it.source()).collect(),
                windows: items.iter().map(|(_, it)| self.place(it).0).collect(),
                epochs: items.iter().map(|(_, it)| it.epoch()).collect(),
                rows: items.iter().map(|(_, it)| self.row_of(it)).collect(),
                cu: out.cu.len(),
                max_seqlen: out.max_seqlen,
                supervised: supervised
                    .map(|m| m.iter().filter(|&&x| x != 0.0).count() as u32)
                    .collect(),
                failures,
                zeroed,
            };
            if self.tx.send(Ok(staged)).is_err() {
                return;
            }
        }
    }

    /// Why one of the chunks `it` reads could not be read, if one could not.
    fn why_failed(&self, it: &Item, chunks: &Chunks) -> Option<Why> {
        self.item_chunks(it).iter().find_map(|&c| {
            let (chunk, _) = &chunks[&(it.source(), it.epoch(), c)];
            chunk.failed.clone()
        })
    }

    /// The dataset row that holds an item's first token.
    fn row_of(&self, it: &Item) -> u64 {
        let (_, token) = self.place(it);
        let (shard, _, _) = self.plan.spans(it.source(), token, token + 1)[0];
        self.rows_of[it.source() as usize][shard as usize]
    }

    /// Count one use of the chunk of document `d` of bin `b`, and drop the chunk after its last.
    fn use_doc(&self, b: &Bin, d: u64, chunks: &mut Chunks) {
        let dp = self.docs_plan.as_ref().expect("a packing plan");
        let k = (b.source, b.epoch, dp.chunk_of(d));
        let (_, keep) = chunks.get_mut(&k).expect("read");
        keep.left -= 1;
        if keep.left == 0 {
            chunks.remove(&k);
        }
    }

    /// Bin `b` is not delivered: its documents are used all the same.
    fn pass_over(&self, b: &Bin, chunks: &mut Chunks) {
        for &d in &b.docs {
            self.use_doc(b, d, chunks);
        }
    }

    /// An item's (number, first token in the stored stream): a window's number in its source's stream of its
    /// epoch, or a bin's in its epoch.
    fn place(&self, it: &Item) -> (u64, u64) {
        match (it, &self.docs_plan) {
            (Item::Window(w), _) => (
                w.token / self.cfg.seq,
                self.plan.stored_token(w.source, w.epoch, w.token),
            ),
            (Item::Bin(b), Some(dp)) => {
                (b.bin, b.docs.first().map_or(0, |&d| dp.doc(b.source, d).0))
            }
            (Item::Bin(_), None) => unreachable!("bins come from a packing plan"),
        }
    }

    /// Copy window `w` into `row`, rewrite it (FIM) and find its segments. Returns the segment starts and, with
    /// `loss_mask`, the targets' mask.
    fn window_into(
        &self,
        row: &mut [i32],
        pos: u64,
        w: &Window,
        chunks: &Chunks,
    ) -> (Vec<usize>, Vec<f32>) {
        let (tb, t1) = (self.cfg.token_bytes, row.len());
        let (c, _) = &chunks[&(w.source, w.epoch, w.chunk)];
        let at = (w.token - c.first) as usize;
        ids_into(row, &c.bytes[at * tb..(at + t1) * tb], tb);
        let mut mask: Vec<f32> = if !self.cfg.loss_mask {
            Vec::new()
        } else if c.loss.is_empty() {
            vec![1.0; t1 - 1]
        } else {
            c.loss[at + 1..at + t1]
                .iter()
                .map(|&m| f32::from(u8::from(m != 0)))
                .collect()
        };
        if let (Some(e), false) = (self.cfg.docs.eos, mask.is_empty()) {
            // (the target after an end-of-document id starts the next document: Megatron's eod_mask_loss)
            for (m, &id) in mask.iter_mut().zip(row.iter()) {
                if id == e {
                    *m = 0.0;
                }
            }
        }
        let (docs, fim) = (&self.cfg.docs, self.cfg.fim.as_ref());
        if !(docs.any() || fim.is_some()) {
            return (Vec::new(), mask);
        }
        let end = w.token + t1 as u64;
        let rel: Vec<usize> = match self.plan.doc_starts(w.source, w.epoch, w.token, end) {
            Some(ds) => ds.iter().map(|&x| (x - w.token) as usize).collect(),
            None => {
                let ds = &self.doc_starts[w.source as usize];
                let (lo, hi) = (
                    ds.partition_point(|&x| x <= w.token),
                    ds.partition_point(|&x| x < end),
                );
                ds[lo..hi].iter().map(|&x| (x - w.token) as usize).collect()
            }
        };
        let seed = self.cfg.seed;
        let starts = shape_window(row, &rel, docs.eos, fim, |k| {
            forebay_plan::philox::philox4x32_10(
                [pos as u32, (pos >> 32) as u32, k, 0x4649_4d00],
                [seed as u32, (seed >> 32) as u32 ^ 0x6669_6d21],
            )
        });
        (starts, mask)
    }

    /// Pack bin `b`'s documents into `row` (each cut to the row, the rest padding), and drop the chunks whose
    /// documents are all used. Returns the segment starts (each document, then the padding) and, with `loss_mask`,
    /// the targets' mask: 0 for targets in another document or in the padding.
    fn bin_into(&self, row: &mut [i32], b: &Bin, chunks: &mut Chunks) -> (Vec<usize>, Vec<f32>) {
        let dp = self.docs_plan.as_ref().expect("a packing plan");
        let (tb, t1) = (self.cfg.token_bytes, row.len());
        let mut starts = Vec::with_capacity(b.docs.len() + 1);
        let mut mask = if self.cfg.loss_mask {
            vec![0f32; t1 - 1]
        } else {
            Vec::new()
        };
        let mut at = 0usize;
        for &d in &b.docs {
            let (first, end) = dp.doc(b.source, d);
            let n = ((end - first) as usize).min(t1 - at);
            let k = (b.source, b.epoch, dp.chunk_of(d));
            let (c, _) = &chunks[&k];
            if n > 0 {
                let off = (first - c.first) as usize;
                ids_into(&mut row[at..at + n], &c.bytes[off * tb..(off + n) * tb], tb);
                if self.cfg.loss_mask {
                    // Input at + i predicts the document's id i + 1 (none for its last id).
                    for i in 0..n - 1 {
                        mask[at + i] = c
                            .loss
                            .get(off + i + 1)
                            .map_or(1.0, |&m| f32::from(u8::from(m != 0)));
                    }
                }
                starts.push(at);
                at += n;
            }
            self.use_doc(b, d, chunks);
        }
        row[at..].fill(self.cfg.packing.unwrap_or(0));
        if at < t1 {
            starts.push(at);
        }
        (starts, mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, RecordBatch, UInt32Array, UInt64Array};
    use arrow::datatypes::Schema;
    use forebay_manifest::{ManifestWriter, Meta, location_fields};

    /// A token lane started from its prepared source with the source's own feed.
    fn started(cfg: TokenLaneConfig) -> Result<TokenLane> {
        let prepared = PreparedTokens::new(cfg)?;
        let feed = prepared.feed();
        prepared.start(feed)
    }

    /// A dataset of token shards (`u32` ids, token `t` of the whole stream has id `base + t`) under a fresh directory.
    fn dataset(name: &str, shards: &[(u32, u64)]) -> (PathBuf, Vec<u32>) {
        dataset_docs(name, shards, None)
    }

    /// [`dataset`], with a document index (`doc_ends`: a document every `docs` tokens of each shard) when given.
    fn dataset_docs(name: &str, shards: &[(u32, u64)], docs: Option<u64>) -> (PathBuf, Vec<u32>) {
        let dir =
            std::env::temp_dir().join(format!("forebay-tokens-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root = forebay_manifest::store_root(dir.to_str().unwrap());
        let mut objects = Vec::new();
        let mut next = [0u32; 2];
        for (i, &(s, n)) in shards.iter().enumerate() {
            let ids: Vec<u8> = (0..n as u32)
                .flat_map(|t| (s * 1_000_000 + next[s as usize] + t).to_le_bytes())
                .collect();
            next[s as usize] += n as u32;
            std::fs::write(dir.join(format!("{i}.bin")), ids).unwrap();
            objects.push(format!("{root}/{i}.bin"));
        }
        let n_rows = shards.len() as u32;
        let mut fields = location_fields("tokens").to_vec();
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(0..n_rows)),
            Arc::new(UInt64Array::from(vec![0u64; shards.len()])),
            Arc::new(UInt32Array::from_iter_values(
                shards.iter().map(|&(_, n)| n as u32 * 4),
            )),
        ];
        let mut blobs = vec!["tokens".to_string()];
        if let Some(d) = docs {
            let mut lens = Vec::new();
            for (i, &(_, n)) in shards.iter().enumerate() {
                let ends: Vec<u8> = (1..=n.div_ceil(d))
                    .flat_map(|k| (k * d).min(n).to_le_bytes())
                    .collect();
                lens.push(ends.len() as u32);
                std::fs::write(dir.join(format!("{i}.ends")), ends).unwrap();
                objects.push(format!("{root}/{i}.ends"));
            }
            fields.extend(location_fields("doc_ends"));
            cols.push(Arc::new(UInt32Array::from_iter_values(n_rows..2 * n_rows)));
            cols.push(Arc::new(UInt64Array::from(vec![0u64; shards.len()])));
            cols.push(Arc::new(UInt32Array::from(lens)));
            blobs.push("doc_ends".into());
        }
        let schema = Arc::new(Schema::new(fields));
        let mut w = ManifestWriter::create(dir.join("_forebay"), schema.clone()).unwrap();
        w.write(&RecordBatch::try_new(schema, cols).unwrap())
            .unwrap();
        let meta = Meta {
            format_version: 0,
            dataset_uri: dir.to_str().unwrap().into(),
            dataset_version: 1,
            blob_columns: blobs,
            scalar_columns: vec![],
            rows: 0,
            builder: "test".into(),
            ..Default::default()
        };
        w.finish(&objects, &[(0, 0, shards.len() as u64)], meta)
            .unwrap();
        (dir, shards.iter().map(|&(s, _)| s).collect())
    }

    /// A host batch's int32 values.
    fn i32s(t: &Option<BatchTensor>) -> Vec<i32> {
        let Some(BatchTensor::Host(t)) = t else {
            panic!("int32 values on the host")
        };
        let b = t.as_bytes().as_chunks::<4>().0;
        b.iter().map(|&v| i32::from_le_bytes(v)).collect()
    }

    /// A host batch's ids, `[B, seq + 1]` int32.
    fn ids(b: &TokenBatch, n: usize) -> Vec<i32> {
        let BatchTensor::Host(t) = &b.tokens else {
            panic!("a host batch")
        };
        // SAFETY: a host int32 batch of n ids.
        unsafe { std::slice::from_raw_parts(t.ptr() as *const i32, n) }.to_vec()
    }

    #[test]
    fn unselected_rows_are_in_no_window() {
        // Rows of 100, 60 and 100 tokens: the middle one is left out, so the stream is ids 0..100 then 160..260.
        let (dir, mut sources) = dataset_docs("rows", &[(0, 100), (0, 60), (0, 100)], Some(1000));
        sources[1] = UNSELECTED;
        let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 4, 16, sources);
        cfg.int64 = false;
        cfg.ordered = true;
        cfg.pool = 1;
        cfg.docs.cu_seqlens = true;
        let mut lane = started(cfg).unwrap();
        let stream: Vec<i32> = (0..100).chain(160..260).collect();
        for step in 0..6u64 {
            let b = lane.next_batch().unwrap();
            let v = ids(&b, 4 * 17);
            for slot in 0..4 {
                let first = (b.windows[slot] * 16) as usize;
                assert_eq!(
                    &v[slot * 17..slot * 17 + 17],
                    &stream[first..first + 17],
                    "step {step}"
                );
                assert!(b.rows[slot] != 1);
                // The window crossing the gap starts a segment where the next row starts (token 100).
                let at = (100usize).checked_sub(first).filter(|&a| a > 0 && a < 16);
                if let Some(a) = at {
                    assert!(
                        i32s(&b.cu_seqlens).contains(&((slot * 16 + a) as i32)),
                        "step {step}"
                    );
                }
            }
        }
        drop(lane);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn partial_epochs_deliver_every_window_once_then_padding() {
        // One source of 5 windows of 8, a global batch of 4 over two ranks: steps of [0 1 | 2 3], [4 pad | pad pad].
        let (dir, sources) = dataset("partial", &[(0, 41)]);
        for rank in 0..2u64 {
            let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 2, 8, sources.clone());
            cfg.int64 = false;
            cfg.ordered = true;
            cfg.pool = 1;
            cfg.last = Last::Partial;
            cfg.rank = forebay_runtime::Rank { size: 2, rank };
            let mut lane = started(cfg).unwrap();
            let mut got = Vec::new();
            for step in 0..4u64 {
                let b = lane.next_batch().unwrap();
                assert_eq!(b.step, step);
                let v = ids(&b, 2 * 9);
                for slot in 0..b.valid {
                    assert_eq!(v[slot * 9], (b.windows[slot] * 8) as i32);
                    got.push((step, b.windows[slot]));
                }
                assert!(v[b.valid * 9..].iter().all(|&x| x == 0), "padding is zeros");
            }
            let want: Vec<(u64, u64)> = if rank == 0 {
                vec![(0, 0), (0, 1), (1, 4), (2, 0), (2, 1), (3, 4)]
            } else {
                vec![(0, 2), (0, 3), (2, 2), (2, 3)]
            };
            assert_eq!(got, want, "rank {rank}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_planners_groups_are_what_the_lane_delivers() {
        // Two sources, shuffled, a Partial tail on two ranks: the preview planner's groups (positions, windows,
        // epochs, real prefix) are the delivered batches', step by step.
        let (dir, sources) = dataset("groups", &[(0, 300), (1, 170)]);
        for rank in 0..2u64 {
            let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 3, 8, sources.clone());
            cfg.last = Last::Partial;
            cfg.rank = forebay_runtime::Rank { size: 2, rank };
            let planner = TokenPlanner::new(&cfg).unwrap();
            let mut lane = started(cfg).unwrap();
            let mut cursor = 0;
            for _ in 0..24 {
                let g = planner.groups.next_group(&mut cursor).unwrap();
                let b = lane.next_batch().unwrap();
                assert_eq!((g.step, g.rank, g.slots), (b.step, rank, 3));
                assert_eq!(g.valid_prefix, b.valid);
                let o = &planner.opened;
                let places: Vec<u64> = g.selection.iter().map(|(_, it)| o.place(it).0).collect();
                let positions: Vec<u64> = g.selection.iter().map(|(p, _)| *p).collect();
                let epochs: Vec<u64> = g.selection.iter().map(|(_, it)| it.epoch()).collect();
                assert_eq!(positions, b.positions);
                assert_eq!(places, b.windows);
                assert_eq!(epochs, b.epochs);
            }
            assert_eq!(cursor, 24);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The planner's groups, then a wait in `take_group` until `open` is set (a feed that is not ready, so the test
    /// can leave the consumer waiting in `next_batch`).
    struct Stalling {
        inner: PlanFeed<TokenGroups>,
        left: usize,
        open: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    }

    impl forebay_source::Feed for Stalling {
        type Selection = Vec<(u64, Item)>;
        type Handle = Group<Vec<(u64, Item)>>;
        type Error = Error;

        fn take_group(&mut self) -> Result<Self::Handle> {
            if self.left == 0 {
                let (m, cv) = &*self.open;
                let mut open = m.lock().unwrap();
                while !*open {
                    open = cv.wait(open).unwrap();
                }
                return Err(Error::Other("feed closed".into()));
            }
            self.left -= 1;
            Ok(self.inner.take_group()?)
        }
    }

    impl ReadyFeed for Stalling {}

    #[test]
    fn a_stop_wakes_a_waiting_consumer_and_a_fresh_lane_starts_over() {
        // The consumer waits for a step the feed never supplies; another thread stops the lane, and the wait ends
        // with an error. The lane finishes (twice), and a lane opened afterwards in the same process delivers the
        // first steps an earlier lane delivered.
        let (dir, sources) = dataset("stop", &[(0, 300), (1, 170)]);
        let cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 3, 8, sources.clone());
        let mut before = started(cfg.clone()).unwrap();
        // (int64 ids: two int32 words each)
        let first: Vec<Vec<i32>> = (0..4)
            .map(|_| ids(&before.next_batch().unwrap(), 3 * 9 * 2))
            .collect();
        before.finish().unwrap();
        let prepared = PreparedTokens::new(cfg.clone()).unwrap();
        let open = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let feed = Stalling {
            inner: prepared.feed(),
            left: 0,
            open: open.clone(),
        };
        let mut lane = prepared.start(feed).unwrap();
        let stop = lane.stop_handle();
        let closer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            stop.stop();
        });
        let t = std::time::Instant::now();
        let Err(e) = lane.next_batch() else {
            panic!("an error")
        };
        assert!(e.to_string().contains("stopped"), "{e}");
        assert!(t.elapsed() < std::time::Duration::from_secs(5));
        closer.join().unwrap();
        // (the worker leaves take_group, and finish joins it)
        *open.0.lock().unwrap() = true;
        open.1.notify_all();
        lane.finish().unwrap();
        lane.finish().unwrap();
        assert!(lane.next_batch().is_err());
        let mut fresh = started(cfg).unwrap();
        for want in &first {
            assert_eq!(&ids(&fresh.next_batch().unwrap(), 3 * 9 * 2), want);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A GPU too busy to finish any upload leaves every staging region with the consumer: it gives them back
    /// while it waits for the next batch, which the worker has no region to make without them.
    /// FOREBAY_GPU_TESTS=1.
    #[test]
    fn a_consumer_waiting_for_a_batch_returns_the_regions_uploaded_meanwhile() {
        if std::env::var("FOREBAY_GPU_TESTS").as_deref() != Ok("1") {
            eprintln!("skipped (set FOREBAY_GPU_TESTS=1)");
            return;
        }
        let (dir, sources) = dataset("busy_gpu", &[(0, 300), (1, 170)]);
        let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 3, 8, sources);
        cfg.device = Device::Cuda(0);
        let regions = staging_regions(&cfg);
        let mut lane = started(cfg).unwrap();
        // The lane's stream does nothing until `busy` is dropped, 200 ms after the last region's upload is queued.
        let (busy, idle) = std::sync::mpsc::channel::<()>();
        let stream = lane.cuda.as_ref().unwrap().stream.clone();
        unsafe extern "C" fn wait(idle: *mut std::ffi::c_void) {
            // SAFETY: the boxed receiver below, handed to this one call.
            let idle = unsafe { Box::from_raw(idle as *mut std::sync::mpsc::Receiver<()>) };
            let _ = idle.recv();
        }
        let idle = Box::into_raw(Box::new(idle)) as *mut std::ffi::c_void;
        // SAFETY: the stream is alive, and `wait` owns the receiver it is given.
        unsafe {
            cudarc::driver::result::stream::launch_host_function(stream.cu_stream(), wait, idle)
        }
        .unwrap();
        let mut kept: Vec<_> = (0..regions).map(|_| lane.next_batch().unwrap()).collect();
        let stop = lane.stop_handle();
        let (done, waited) = std::sync::mpsc::channel::<()>();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            drop(busy);
            // (a lane that never delivers fails the test instead of hanging it)
            if waited
                .recv_timeout(std::time::Duration::from_secs(10))
                .is_err()
            {
                stop.stop();
            }
        });
        kept.push(lane.next_batch().expect("the batch after the busy spell"));
        done.send(()).unwrap();
        release.join().unwrap();
        assert_eq!(kept.last().unwrap().step, regions as u64);
        drop(kept);
        lane.finish().unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_feed_error_reaches_the_consumer_after_the_steps_before_it() {
        let (dir, sources) = dataset("feed_error", &[(0, 300)]);
        let cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 3, 8, sources);
        let prepared = PreparedTokens::new(cfg).unwrap();
        let feed = Stalling {
            inner: prepared.feed(),
            left: 2,
            // (open: the third take_group fails at once)
            open: Arc::new((std::sync::Mutex::new(true), std::sync::Condvar::new())),
        };
        let mut lane = prepared.start(feed).unwrap();
        assert_eq!(lane.next_batch().unwrap().step, 0);
        assert_eq!(lane.next_batch().unwrap().step, 1);
        let Err(e) = lane.next_batch() else {
            panic!("an error")
        };
        assert!(e.to_string().contains("feed closed"), "{e}");
        lane.finish().unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn steps_place_positions_by_epoch_end_policy() {
        let s = |last| Steps {
            per_epoch: 5,
            global: 2,
            last,
        };
        let wrap = s(Last::Wrap);
        assert_eq!(
            (0..3).map(|e| wrap.epoch_first_step(e)).collect::<Vec<_>>(),
            [0, 3, 5]
        );
        assert_eq!(
            (4..7).map(|p| wrap.sample(p)).collect::<Vec<_>>(),
            [4, 5, 6]
        );
        let part = s(Last::Partial);
        assert_eq!(
            (0..3).map(|e| part.epoch_first_step(e)).collect::<Vec<_>>(),
            [0, 3, 6]
        );
        // Step 2 holds sample 4 and padding (sample 0 again); step 3 starts epoch 1 (sample 5).
        assert_eq!(
            (4..8).map(|p| part.sample(p)).collect::<Vec<_>>(),
            [4, 0, 5, 6]
        );
        assert_eq!(
            (0..4).map(|t| part.valid(t, 2, 0)).collect::<Vec<_>>(),
            [1, 1, 1, 1]
        );
        assert_eq!(
            (0..4).map(|t| part.valid(t, 2, 1)).collect::<Vec<_>>(),
            [1, 1, 0, 1]
        );
        assert_eq!(part.epoch_of(5), 0);
        assert_eq!(part.epoch_of(6), 1);
        let drop = s(Last::Drop);
        assert_eq!(
            (0..3).map(|e| drop.epoch_first_step(e)).collect::<Vec<_>>(),
            [0, 2, 4]
        );
        assert_eq!(
            (3..6).map(|p| drop.sample(p)).collect::<Vec<_>>(),
            [3, 5, 6]
        );
    }

    #[test]
    fn packed_chunks_are_dropped_on_every_rank() {
        // 64 documents of 31 tokens, 4 per chunk and 2 chunks per pool: each rank packs some of a chunk's
        // documents, the other rank the rest, and still drops the chunk once its stream passes the pool.
        let (dir, sources) = dataset_docs("packed", &[(0, 64 * 31)], Some(31));
        for size in [1u64, 2] {
            let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 2, 30, sources.clone());
            cfg.packing = Some(0);
            cfg.chunk = 4;
            cfg.pool = 2;
            cfg.rank = forebay_runtime::Rank { size, rank: 0 };
            let mut lane = started(cfg).unwrap();
            let mut most = (0, 0);
            for _ in 0..64 * 8 / (2 * size) {
                lane.next_batch().unwrap();
                let (c, b) = lane.held();
                most = (most.0.max(c), most.1.max(b));
            }
            // At most this pool's and the next pool's chunks (read ahead) stay.
            assert!(most.0 <= 2 * 2, "world size {size}: {most:?} held");
            assert!(most.1 <= 4 * 4 * 31 * 4, "world size {size}: {most:?} held");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn batches_hold_the_planned_windows_across_shards_sources_and_epochs() {
        // Source 0: 3 shards, 1500 tokens; source 1: one of 400 (several epochs over the run).
        let (dir, sources) = dataset("plan", &[(0, 700), (1, 400), (0, 300), (0, 500)]);
        let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 8, 16, sources);
        cfg.weights = vec![3.0, 1.0];
        cfg.int64 = false;
        cfg.chunk = 4;
        cfg.pool = 3;
        cfg.block = 8;
        let mut lane = started(cfg).unwrap();
        let mut seen = std::collections::HashSet::new();
        for step in 0..60u64 {
            let b = lane.next_batch().unwrap();
            assert_eq!(b.step, step);
            let BatchTensor::Host(t) = &b.tokens else {
                panic!("a host batch")
            };
            assert_eq!(t.shape, vec![8, 17]);
            // SAFETY: a host int32 [8, 17] batch.
            let v = unsafe { std::slice::from_raw_parts(t.ptr() as *const i32, 8 * 17) };
            for slot in 0..8 {
                let w = lane.plan().window(b.positions[slot]);
                assert_eq!(
                    (w.source, w.token / 16, w.epoch),
                    (b.sources[slot], b.windows[slot], b.epochs[slot])
                );
                let want: Vec<i32> = (0..17)
                    .map(|t| (w.source as u64 * 1_000_000 + w.token + t) as i32)
                    .collect();
                assert_eq!(
                    &v[slot * 17..slot * 17 + 17],
                    &want[..],
                    "step {step} slot {slot}"
                );
                seen.insert((w.source, w.epoch));
            }
        }
        assert!(
            seen.contains(&(1, 2)),
            "the small source cycled its epochs: {seen:?}"
        );
        drop(lane);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn fim(rate: f64, spm_rate: f64) -> FimSpec {
        FimSpec {
            rate,
            spm_rate,
            prefix: -1,
            middle: -2,
            suffix: -3,
        }
    }

    #[test]
    fn segments_start_at_indexed_ends_and_after_eos() {
        let mut t = vec![5, 6, 0, 7, 8, 9, 0, 1, 2];
        let starts = shape_window(&mut t, &[5, 9, 0], Some(0), None, |_| [0; 4]);
        assert_eq!(starts, vec![0, 3, 5, 7]);
        assert_eq!(
            t,
            vec![5, 6, 0, 7, 8, 9, 0, 1, 2],
            "no FIM: the window is untouched"
        );
    }

    #[test]
    fn fim_rewrites_psm_and_spm_and_keeps_the_trailing_eos() {
        // One segment 10..16 then eos: cut at 2 and 4 of its 6-id body.
        let mut t = vec![10, 11, 12, 13, 14, 15, 0, 20, 21, 22, 23, 24, 25, 26];
        let starts = shape_window(&mut t, &[], Some(0), Some(&fim(0.5, 0.0)), |k| {
            if k == 0 {
                [0, 2, 4, u32::MAX]
            } else {
                [u32::MAX, 0, 0, 0]
            }
        });
        // PSM: P 10 11 S 14 15 M 12 13 eos | 20 21 22 ... cut back to 14 ids.
        assert_eq!(
            t,
            vec![-1, 10, 11, -3, 14, 15, -2, 12, 13, 0, 20, 21, 22, 23]
        );
        assert_eq!(starts, vec![0, 10]);
        let mut t = vec![10, 11, 12, 13, 14, 15, 0];
        shape_window(&mut t, &[], Some(0), Some(&fim(1.0, 1.0)), |_| [0, 4, 2, 0]);
        // SPM: P S 14 15 M 10 11 (12 13 eos cut off)
        assert_eq!(t, vec![-1, -3, 14, 15, -2, 10, 11]);
    }

    #[test]
    fn fim_rate_zero_changes_nothing() {
        let mut t: Vec<i32> = (0..20).collect();
        let starts = shape_window(&mut t, &[7], None, Some(&fim(0.0, 0.0)), |_| [0, 1, 2, 3]);
        assert_eq!(t, (0..20).collect::<Vec<_>>());
        assert_eq!(starts, vec![0, 7]);
    }

    #[test]
    fn shuffled_documents_cut_windows_from_whole_documents_in_a_new_order_each_epoch() {
        // One source of 1000 ids in two shards, documents of 37 ids (the last of each shard shorter).
        let (dir, sources) = dataset_docs("docshuffle", &[(0, 600), (0, 400)], Some(37));
        let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 4, 16, sources.clone());
        cfg.int64 = false;
        cfg.chunk = 4;
        cfg.pool = 3;
        cfg.shuffle_documents = true;
        cfg.docs.cu_seqlens = true;
        let mut lane = started(cfg.clone()).unwrap();
        let windows = lane.plan().windows()[0] as usize;
        assert_eq!(windows, 999 / 16);
        // The documents, as id ranges: each shard's ends every 37 ids.
        let mut docs: Vec<(i32, i32)> = Vec::new();
        for (base, n) in [(0i32, 600i32), (600, 400)] {
            let mut a = 0;
            while a < n {
                docs.push((base + a, base + (a + 37).min(n)));
                a += 37;
            }
        }
        // Each epoch's stream, rebuilt from its windows: stream[w * 16 + i] is window w's id i.
        let mut streams = vec![vec![-1i32; windows * 16 + 1]; 3];
        for step in 0..(3 * windows as u64).div_ceil(4) {
            let b = lane.next_batch().unwrap();
            assert_eq!(b.step, step);
            let v = ids(&b, 4 * 17);
            for slot in 0..4 {
                let Some(stream) = streams.get_mut(b.epochs[slot] as usize) else {
                    continue;
                };
                let w = b.windows[slot] as usize;
                let row = &v[slot * 17..slot * 17 + 17];
                for (i, &id) in row.iter().enumerate() {
                    assert!(stream[w * 16 + i] == -1 || stream[w * 16 + i] == id);
                    stream[w * 16 + i] = id;
                }
                // Each document start inside the window's inputs is a segment boundary.
                for (i, id) in row.iter().enumerate().take(16).skip(1) {
                    if docs.iter().any(|d| d.0 == *id) {
                        assert!(i32s(&b.cu_seqlens).contains(&((slot * 16 + i) as i32)));
                    }
                }
                assert_eq!(b.rows[slot], u64::from(row[0] >= 600));
            }
        }
        for (epoch, stream) in streams.iter().enumerate() {
            // Every id at most once, and each document's ids together and in order.
            assert!(
                stream.iter().all(|&x| x >= 0),
                "epoch {epoch}: every window delivered"
            );
            let mut sorted: Vec<i32> = stream.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(
                sorted.len(),
                stream.len(),
                "epoch {epoch}: every token once"
            );
            let mut at = 0;
            while at < stream.len() {
                let d = docs
                    .iter()
                    .find(|d| d.0 <= stream[at] && stream[at] < d.1)
                    .unwrap();
                let n = ((d.1 - stream[at]) as usize).min(stream.len() - at);
                assert!(
                    at == 0 || stream[at] == d.0,
                    "epoch {epoch}: a document cut at {at}"
                );
                assert_eq!(
                    &stream[at..at + n],
                    &(stream[at]..stream[at] + n as i32).collect::<Vec<_>>()[..]
                );
                at += n;
            }
        }
        assert!(
            streams[0] != streams[1] && streams[1] != streams[2],
            "a new order each epoch"
        );
        // Resuming at a later step delivers the same batches.
        let mut again = started(TokenLaneConfig {
            start_step: 20,
            ..cfg.clone()
        })
        .unwrap();
        let mut fresh = started(cfg).unwrap();
        for _ in 0..20 {
            fresh.next_batch().unwrap();
        }
        for _ in 0..10 {
            let (a, b) = (fresh.next_batch().unwrap(), again.next_batch().unwrap());
            assert_eq!(ids(&a, 4 * 17), ids(&b, 4 * 17));
            assert_eq!(i32s(&a.cu_seqlens), i32s(&b.cu_seqlens));
        }
        drop((lane, fresh, again));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn source_samples_count_what_the_steps_deliver() {
        let (dir, sources) = dataset("srcsamples", &[(0, 700), (1, 400), (0, 300)]);
        for last in [Last::Wrap, Last::Drop, Last::Partial] {
            let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 3, 16, sources.clone());
            cfg.weights = vec![3.0, 1.0];
            cfg.block = 8;
            cfg.last = last;
            cfg.rank = forebay_runtime::Rank { size: 2, rank: 0 };
            let pl = TokenPlanner::new(&cfg).unwrap();
            let o = &pl.opened;
            for steps in [0u64, 1, 7, 13, 40, 101] {
                let mut want = [0u64; 2];
                for t in 0..steps {
                    let valid = o.steps.valid(t, 1, 0);
                    for p in t * 6..t * 6 + valid {
                        want[o.item(p).source() as usize] += 1;
                    }
                }
                assert_eq!(o.source_samples(steps), want, "{last:?} {steps} steps");
            }
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn supervision_counts_masked_targets_of_a_pass() {
        // 200 ids in documents of 37; with eos 74 (an id of the stream), the target after it does not count.
        let (dir, sources) = dataset_docs("supervision", &[(0, 200)], Some(37));
        let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 2, 16, sources);
        cfg.loss_mask = true;
        let all = supervision(&cfg).unwrap();
        assert_eq!(
            all,
            vec![Supervision {
                targets: 12 * 16,
                supervised: 12 * 16
            }]
        );
        cfg.docs.eos = Some(74);
        assert_eq!(supervision(&cfg).unwrap()[0].supervised, 12 * 16 - 1);
        cfg.docs.eos = None;
        cfg.packing = Some(0);
        cfg.chunk = 1;
        // Documents of 37 ids (the last 15) in samples of 17: each keeps 17 ids and 16 targets, the last 14.
        assert_eq!(
            supervision(&cfg).unwrap()[0],
            Supervision {
                targets: 5 * 16 + 14,
                supervised: 5 * 16 + 14
            }
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
