# Reuse and caching

A training run uses most rows more than once: across epochs, when the plan oversamples rare classes, when
several crops come from one video, and when overlapping boxes come from one volume. A repeated use can be
almost free or cost a full read and decode, depending on where an earlier copy still is. The plan decides
how often each row is used; five caches then make the repeated uses cheaper, and the last row of the table is a
cache of the plan itself. `plan.view()` and `pipe.view()` show the effect of most of them before you train. To skip to the answer, see [Choosing what to turn on](#choosing-what-to-turn-on).

Every level works from the plan. forebay knows every step's samples before training starts, so a cache knows
when each item it holds is needed next. The decoded pools and the local cache use that to keep the items needed
soonest, which is the most hits a cache of their size can give. A loader that sees each request only when it
arrives can only guess, for example by keeping the items used most recently.

| | what a repeated use skips | how to get it | what shows it |
|---|---|---|---|
| [the plan](#in-the-plan-oversampling) | nothing yet: it decides how often each row is used | `weights=`, `Balance`, `Mixture`, `RepeatFactor` | `plan.view()`: uses per row |
| [a resident window](#a-resident-window-one-read-several-uses) | the read | `Plan(window=forebay.StorageWindow(reuse=k))` | `plan.view()`: reads and bytes per step |
| [decoded pools](#decoded-pools-one-decode-several-uses) | the read and the decode | `gpu_pool_mb=` for images and video, `decoded_pool_mb=` for audio and boxes | `pipe.view()`: pool hits (`resolve=True` for images and video) |
| [the page cache](#the-page-cache-warm-epochs) | the read from storage | local datasets that fit in RAM | `fincore`; `prime_for` says whether the data fits |
| [the cache](#the-cache-remote-data-kept-locally) | the read from the object store | `forebay.tuning.IO(cache_mb=)` for remote datasets | `pipe.stats()["io"]`: cache hits and bytes fetched |
| [at rest](#at-rest-priming) | storing and moving the bytes twice | `forebay.prime`, `forebay.priming.prime_for` | the prime report: unique blobs, sharing |
| [the plan's working set](#the-plans-working-set) | compiling the plan again | automatic for row-level plans | `~/.cache/forebay/working` |

## In the plan: oversampling

The plan decides how often each row is used. Weights above 1, and the balance and mixture terms, give a
row several uses per epoch, so rare classes and important sources are seen more often
([Sampling and balance](sampling.md)). The plan is fixed before any read: the same seed gives the same uses
on any machine. The levels below decide what those uses cost. Without a window, every use is a read of its
own.

Each use is augmented afresh by default: a repeat gets its own crop, flip and augmentation parameters.
`Plan(draws=forebay.Draws.PER_EPOCH)` makes a row's repeats within an epoch exact, and `PER_ROW` keeps a row's
augmentation the same in every epoch ([The model](randomness.md#which-uses-look-the-same)). Exact repeats are the
same clip, so the video pool below serves them.

## A resident window: one read, several uses

A [window plan](shuffle.md#window-plans) turns several uses of a row into one read: a repeated use of a
resident row costs a pool hit instead of a read, up to `reuse` times (default 4).

The example below writes 800 small JPEGs in four classes, uses the owls three times as often as the
others, and compares what the first 20 steps read under three plans. The plan view computes this from the
plan alone, with no IO and no GPU:

```python
--8<-- "snippets/reuse_levels.py"
```

```text
plan              uses  rows  reads  MB read
global shuffle    1000   690    866     9.25
window, reuse=1   1000   686     14    17.17
window, reuse=3   1000   655      5     6.07
```

The global shuffle reads each use separately. The scheduler merges a few neighbouring reads, which leaves
866 requests for 1,000 uses. A window with `reuse=1` reads in blocks, so it needs only 14 requests, but it
reads a row again for each repeated use. With `reuse=3`, the repeated owl uses come from the pool: 5
requests, and a third of the bytes.

The repeated uses land in nearby batches, which costs some randomness
([Shuffling and IO cost](shuffle.md#window-plans)); the pool's host memory is in
[Memory and caching](memory.md#window-plans-resident-pool).

## Decoded pools: one decode, several uses

A window saves the read, but each use still decodes its row. A decoded pool keeps the decoded result, so a
repeated use skips the decode too. Turn one on when decode is the bottleneck and uses repeat:

- **Images** in a window plan: `forebay.tuning.Image(gpu_pool_mb=)` keeps whole decoded images in VRAM. A
  repeated use cuts a fresh crop and flip from the decoded image. With the pool on, images decode whole at
  full resolution, hit or miss, so the output never depends on whether a use hit the pool. When the dataset
  has each image's width and height (indexing records them), the plan says when each image is used again, and a
  full pool drops the one needed furthest ahead. Without them it frees a window's images two windows later. Size
  the pool for most of a window's decoded images: whole decodes cost more than crops, so a pool that hits too
  rarely is slower than none. On ImageNet-500/100 with four uses per row and 64 MB windows (RTX 2060 SUPER,
  batch 256), 256 MB of pool hit 31 % of the uses and ran at 17.2k images/s against 18.1k with no pool, while
  1 GB hit 74 % and ran at 33.5k.
- **Video**: `forebay.tuning.Video(gpu_pool_mb=)` keeps a clip's shown frames in VRAM. Several units of one
  video often show the same frames: the crops of a multi-view clip, or a keyframe-aligned clip drawn again in
  an oversampled video ([Video](../guides/video.md#decoded-pools)). Random clip starts rarely repeat frames,
  and their frames are known only once each clip is planned, so the pool drops the oldest clip first. With
  exact repeats (`Plan(draws=forebay.Draws.PER_EPOCH)` or `PER_ROW`), a repeat shows the same clip, and the
  plan says when each clip is shown next: the pool keeps the clips needed soonest, as the audio and box
  pools do.
- **Audio and boxes**: `forebay.tuning.Pools(decoded_pool_mb=)` keeps a row's decoded samples, or a
  volume's decompressed chunks, in host memory ([Audio](../guides/audio.md)). The plan says when each value
  is used again, so a full pool drops the value needed furthest ahead, and does not keep a value needed later
  than everything it holds. That is the most hits a pool of its size can give.
- **Boxes on the GPU**: `forebay.tuning.Pools(gpu_pool_mb=)` keeps the volume chunks that nvCOMP decompressed in
  VRAM, dropped by the same rule. A box whose chunks are all there needs no read and no upload: the GPU cuts it
  from the pool.
- **Tensors on the GPU**: with the same setting, `forebay.Tensor` columns stored raw (embeddings, features, small
  images) stay in VRAM whole, when every row fits in the pool. They are loaded before the first batch, and each batch
  is then gathered on the GPU. When they do not fit, the pipeline warns and reads them as usual.

The pools are tuning, not part of the data: they change the speed, never the batches. They are off by
default, because when nothing repeats their memory is better spent elsewhere. `pipe.view()` models their hits
(with `resolve=True` for images and video), so you can size one before a run; what each costs in memory is
in [Memory and caching](memory.md#where-the-memory-goes).

## The page cache: warm epochs

A local dataset that fits in free RAM is read from storage once, and every later epoch is served from memory,
with no setting ([Memory and caching](memory.md#the-page-cache)). Priming, the next level, makes a dataset
small enough to fit more often.

## The cache: remote data kept locally

A dataset on S3 or an HTTP server is fetched again every epoch, and each fetch pays the store's latency and
its request cost. `forebay.tuning.IO(cache_mb=)` keeps the fetched items locally, so a later epoch reads them
from there instead. `cache_store` says where:

| `cache_store` | where the items are | later runs | reads |
|---|---|---|---|
| `forebay.CacheStore.DISK` (default) | files under `cache_dir` (default `~/.cache/forebay/data`) | find them again | into host memory, as from the store |
| `forebay.CacheStore.RAM` | the host memory of the process, until it ends | start empty | into host memory, with no file system in between |
| `forebay.CacheStore.GPU_DIRECT` | files under `cache_dir` | find them again | the tensor source on a GPU reads them straight into the batch, with no host copy |

Each dataset gets its own directory under `cache_dir`, and the processes of one machine can share it; each
process counts its own entries against `cache_mb`. A new version of the dataset's manifest starts a new
directory, so a dataset written again at the same location is never read from the old files. A cache in RAM
counts against the process's memory, so size it with the rest of the pipeline's
([Memory and caching](memory.md#budgeting-a-container)).

`GPU_DIRECT` reads with GPUDirect Storage (NVIDIA's cuFile library, part of the CUDA toolkit). With the
`nvidia-fs` driver and a supported NVMe file system, the disk writes into GPU memory directly. Elsewhere cuFile
runs in compatibility mode and reads through a host buffer of its own, which still saves the source's staging
copy. Without the cuFile library, and in sources other than the tensor source, the files are read as with `DISK`.

When the dataset does not fit, the plan decides what stays. The plan knows when every item is read next, so a
full cache drops the items read furthest ahead, and does not keep an item read later than all of those. A
cache that holds half the dataset serves about half of each later epoch, whatever the shuffle. When
nearby items are fetched in one request, the bytes between them are other items: the cache keeps the ones the
plan reads soon, so they cost no request of their own.

Every source reads through the cache except image clips. A window plan keeps each block's reads as entries,
used again by the windows that read the block. A video clip's byte range changes from epoch to epoch, so video
reads its clips in 1 MiB pieces of each video. The pieces are the entries, and the plan keeps the pieces of the
videos it reads soonest.

The plan also says what comes next, so the cache does not wait for the source to ask. While the source's own reads
leave the store idle, the cache fetches the items the plan reads later, up to an epoch ahead. It fetches only
items it would keep, so a cache full of items needed sooner fetches nothing. The first epoch then fills the cache
in the gaps between the source's reads, rather than only from them. `forebay.tuning.IO(cache_prefetch=False)` turns
this off.

The cache changes the speed, never the batches. `pipe.tuned(forebay.Tuning(io=forebay.tuning.IO(
cache_mb=200_000)))` gives it 200 GB, and `pipe.stats()["io"]` reports its hits and the bytes still
fetched from the store.

## At rest: priming

[Priming](priming.md) writes a copy of the dataset in the layout and size the plan reads. It helps reuse in
three ways:

- **The training resolution.** Images stored at the size the source crops from are often an order of
  magnitude smaller than the originals, so a dataset that did not fit in the page cache now does.
  `prime_for` reports whether it fits.
- **Values stored once.** A blob several rows use, such as a frame two optical-flow pairs share, is
  written once, at its first use. Later rows point at that copy.
- **The read order.** Rows are written in the order the plan reads them, in groups of the plan's block
  size, so a window's block read is one contiguous range.

## The plan's working set

A later run of the same plan starts faster. Compiling `where`, `rows` and the weight terms gives every row
its expected uses per epoch, one float64 per row. forebay caches that result per plan and dataset version,
so the next run skips loading every attribute ([Sampling and balance](sampling.md#the-working-set)). Any
change to the dataset or its annotations compiles it again.

## Compared with FFCV

FFCV is the loader closest to forebay's approach: it also stores a dataset in a layout made for training.
Its reuse, read from its source, against forebay's:

| level | forebay | FFCV |
|---|---|---|
| the plan | `weights=`, `Balance`, `Mixture`, `RepeatFactor`; `plan.view()` shows each row's uses | no oversampling built in |
| a resident window | `StorageWindow(reuse=k)`: one read serves up to `k` uses while the row is resident | `OrderOption.QUASI_RANDOM` draws each batch from a buffer of 6 pages, so fewer pages are read; each sample is still read once per use (not available in distributed mode) |
| compressed bytes in memory | the window's host pool and the local cache, both scheduled from the plan | a process cache of pages, scheduled from the epoch's order |
| decoded values | GPU pools for images and video, host pools for audio and boxes, evicting by next use | none |
| the page cache | local datasets | `os_cache=True` (memory-mapped file) |
| at rest | priming stores each value at the training resolution, and a value several rows use once | the writer stores images at a chosen size (`max_resolution`); each row keeps its own copy |

## Choosing what to turn on

- **Nothing repeats** (one pass over a large dataset, no oversampling): skip the window and the pools. Prime
  for size and read order, and read in blocks.
- **The plan oversamples** over remote or large data: use a window with `reuse` around the largest
  oversampling factor, and check the label diversity in `pipe.tradeoffs()`.
- **Decode is the bottleneck and uses repeat** (`pipe.explain()` says so): add the decoded pool of the source
  that repeats, sized from `pipe.view(resolve=True)`.
- **The dataset is just larger than RAM**: prime it at the training resolution. It will often fit, and every
  epoch after the first is then served from memory.
