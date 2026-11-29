# Memory and caching

A pipeline holds memory in five places: host RAM (read arenas and staging regions), GPU memory (output
pools, device staging, decoded pools), the OS page cache (the files it reads), window plans' resident
pool, and the batches your training loop keeps. All of them are sized by a few knobs with defaults that fit
a workstation; this page says what each one costs, so you can budget a container and know which knob to
turn when memory is short or a lane is starved.

## Where the memory goes

| where | what | grows with | freed |
|---|---|---|---|
| host, read arena | the bytes of reads in flight (compressed files, blocks) | batch size x item size x look-ahead | when the pipeline is closed |
| host, staging regions | decoded pixels / samples on the way to the GPU: pinned on a GPU pipeline, plain host memory on the CPU | batch bytes x regions | when the pipeline is closed |
| host, decoded pool | optional: decoded audio, decompressed volume chunks (`forebay.tuning.Pools(decoded_pool_mb=)`) | what you set | when the pipeline is closed |
| GPU, output pools | one buffer per batch in flight, per output column | batch bytes x `max_batches_out` | when the pipeline is closed |
| GPU, device staging | the lane's upload target, same size as one staging region | batch bytes | when the pipeline is closed |
| GPU, decoded pool | optional: whole decoded images or video frames (`forebay.tuning.Image(gpu_pool_mb=)`, `forebay.tuning.Video(gpu_pool_mb=)`) | what you set | when the pipeline is closed |
| page cache | every file the pipeline read, as the kernel keeps it | the data read | by the kernel, under pressure |

Pools and regions are created when the pipeline starts iterating and live until its iteration is closed
(`pipe.iter()` generators close on `close()` or garbage collection); a pipeline you finish with does not
keep them. Output pools allocate buffers on demand up to their cap, so a loop that returns each batch
quickly uses fewer than the cap.

## Host RAM

**Read arena.** Reads land in an arena of host memory, and the decode threads read from it. For image
pipelines on local files it is sized from the work in flight, `2 x batch x (lookahead + 2) x mean item
bytes`, within 32 to 256 MiB; remote stores, clips and window plans use 256 MiB or more (a window plan's
arena is `4 x (pool + block) + 2 x block`, below). `forebay.tuning.Image(read_arena_mb=)` overrides it. The arena is
touched when the lane starts, so its size shows in the resident set at once. Reads in flight from remote
stores are capped separately by `forebay.tuning.IO(max_inflight_mb=)` (512 MiB by default; about bandwidth x round-trip
time).

**Staging regions.** The image lane decodes into `staging_buffers` regions (6 by default; `Tuning`), each at least one
batch of output bytes and at least 16 MiB. A region grows to the largest batch it has had to hold (items that do not fit are
decoded into pageable memory and copied, counted in `explain()`'s "spilled" line), so bucketed or
short-edge pipelines settle at their biggest canvas. `forebay.tuning.Image(staging_mb=)` sets the starting
size. On the CPU path the regions are the batches themselves: the lane adds `max_batches_out` more, one
for each batch your loop may hold, and each is one batch (`3 x B x H x W` bytes plus a small header).

The other lanes keep pinned regions too: audio `lookahead + 2` regions of one `float32 [B, C, T]` batch (the
budget's bound with [`Budget`][forebay.Budget]), patches `lookahead + 2` of one batch of patches and
labels (more with GPU decompression, which stages compressed chunks), video 3 audio regions when `.audio`
is on. The tensor lane stages `local_staged_mb` (8 MiB) or `remote_staged_mb` (64 MiB) of chunks
in flight, not whole batches.

!!! note "Pinned memory is counted when it is touched"
    A pinned region is page-locked, which the kernel will not swap, but the resident set counts its pages
    only once the lane has written to them. On the toy data (10 KB images) the default six regions show a
    few MB in `VmRSS` (as `RssShmem`, the driver's mapping), while `staging_buffers=40` shows 660 MB. On real
    data the lane touches what it decodes, so budget with the full size
    `staging_buffers x max(batch bytes, 16 MiB)`, not what a freshly started pipeline shows.

**Decoded pools.** `forebay.tuning.Pools(decoded_pool_mb=)` (off by default) keeps a row's decoded audio samples, or a
volume's decompressed chunks (patches with CPU decompression), in host memory so later uses skip the decode.
Outputs never depend on it. `plan_view()` models the hits (`pool_hit`), so you can size it before a run.

## GPU memory

- **Output pools**: one device buffer per batch in flight per output column, at most `max_batches_out`
  (4 by default; `forebay.tuning.Loader(max_batches_out=)`) of them, each one batch. Image, video, audio, tensor and
  patch lanes each have their own; a tensor lane has one per tensor column. With the default `prefetch`
  (2 batches gathered ahead on helper threads) the lanes' cap is `max_batches_out + 2 x prefetch + 2` (10),
  so batches in the helper queues are counted, not just the ones your loop holds. Stages after the lane
  (`.augment`, `Normalize`) write new arrays that are not part of these pools: a float32 batch after
  `Normalize` is four times the uint8 one.
- **Device staging**: the lane's upload target, the size of one staging region.
- **Video**: a pool of `max_batches_out` decoded batches, plus up to `hybrid_extra_mb` (1024 MiB) of extra
  buffers for hybrid decode, plus audio buffers with `.audio`. A batch is `B x T x 3 x H x W` bytes; clips
  of 16 frames at 224 x 224 are 2.4 MB each.
- **Decoded pools**: `forebay.tuning.Video(gpu_pool_mb=)` / `forebay.tuning.Image(gpu_pool_mb=)` (window plans), in MiB of VRAM, off by default.
  Video: a clip's shown frames at full resolution, for later clips that use the same frames. Images with a
  window plan: whole decoded images, cut again for the further uses of a read ([Shuffling and IO
  cost](shuffle.md)). They are fixed-size caches: set them to what you can spare, not to what you want to
  hold.
- **The CUDA context** and the built-in kernels cost a fixed amount per process and per device (torch's
  own context was 106 MB in `nvidia-smi` on the measured machine).

## What holding batches costs

Each batch your loop gets is a view of a pool buffer for as long as you hold it. The lane cannot reuse
that buffer until you drop the last reference: the batch is returned to the pool when the tensor is
garbage-collected (or, for DLPack and `export()`, when the consumer releases it). Per-step code that
lets the batch go out of scope costs nothing extra. Code that keeps batches (a list of the last N images,
a replay buffer, a logged example) keeps pool buffers, and if it keeps all `max_batches_out` of them, the
lane has nothing to write into and stops. After 30 s the pipeline prints

```text
forebay: the training loop has held all 2 output batch buffers for 30 s; if it keeps batches (e.g. a list of tensors), clone what you keep or raise max_batches_out
```

and goes on waiting; it is a deadlock until you release one. `.clone()` what you keep (it is then your
memory, from torch's allocator), or raise `max_batches_out` by the number you keep. Only the lane's own
output is pooled: an array that a stage made (after `.augment`, `.map`) is not, so keeping those does not
stall the lane, but it is your memory and it grows with what you keep.

`lookahead` (batches planned and read ahead, default 4) does not hold GPU memory itself. It sizes the read
arena (above) and the number of staging regions the audio, patches and video lanes keep (`lookahead + 2`),
and with hybrid video decode it adds up to `hybrid_extra_mb` of VRAM.

## The page cache

forebay reads files with ordinary buffered ranged reads (not `O_DIRECT`), so everything it reads passes
through the OS page cache and stays there until the kernel needs the memory. That is the intended path
for data that fits: the first epoch is cold (reads come from the disk or the network filesystem), later
ones are warm, and a warm epoch needs no storage bandwidth. The throughput tables in this documentation
are warm ones ([Performance](../performance/index.md)).

- The cache is the kernel's, shared by every process, and reclaimable. It does not count against your
  process's resident set, but in a container the pages charged to the cgroup count towards its limit until
  they are reclaimed. A container limit does not make a read fail; it makes the kernel evict, so a dataset
  larger than the limit is read from storage each epoch, whatever else you set.
- Whether the dataset stays warm depends on its size against the free RAM, which is what
  [baking](bake.md) is for: a baked copy at the training resolution is often an order of magnitude
  smaller than the original JPEGs. `bake_for` prints whether the baked data fits the page cache.
- Plan the shuffle to the storage ([Shuffling and IO cost](shuffle.md)): a global shuffle of a cold
  dataset larger than the cache reads randomly; a window plan reads blocks of adjacent rows.
- For measurements, warm the cache the way the real run has it. `forebay.tune` measures what it reads
  ([Tuning](tuning.md)). `fincore` (util-linux) shows how much of a file is resident, and
  `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` evicts a file's clean pages for a cold run.

## Window plans' resident pool

A [`Window`][forebay.Window] plan reads blocks of `block_mb` (16) of adjacent rows whole into a pool of
`pool_mb` (256) of compressed bytes, and serves each row up to `reuse` times from it. The lane keeps the
current window, the one before it (for carried uses) and two prefetching resident, so its read arena is

```text
4 x (pool_mb + block_mb) + 2 x block_mb    (at least 256 MiB)
```

with the defaults, 1.1 GiB of host memory, not 256 MiB ([`Window.memory_mb`][forebay.Window.memory_mb] computes
it). The pool is clipped to the dataset's stored size
plus one block, so a small dataset does not pay for a pool it cannot fill. A smaller arena would deadlock,
so the bound is not tunable below this; to use less, lower `pool_mb` (each halving halves the arena, and
costs reuse: fewer rows sit in the pool to draw from). `forebay.tuning.Image(gpu_pool_mb=)` is the VRAM
side (above).

## Budgeting a container

Add the pieces for your pipeline; every number below is per process (one per GPU under `torchrun`).

1. **Interpreter and libraries**: torch alone is about 0.6 GB resident; a CUDA context adds more on the
   GPU side and some host memory.
2. **Staging**: `staging_buffers x staging bytes` (image lane, defaults: `6 x max(batch bytes, 16 MiB)`), plus
   the other lanes' regions above. This is pinned: the kernel cannot swap it, and in a cgroup it counts
   in full once touched.
3. **Read arena**: 32 to 256 MiB for local image pipelines, 256 MiB or the window bound otherwise.
4. **Decoded and window pools**: whatever you set.
5. **Your loop**: the model, the optimiser, anything that holds batches.
6. **The page cache**: not a limit on the process, but give a dataset that should stay warm room in
   the container's memory, or the epochs after the first are cold again.

`forebay.host.available_ram_bytes()` is what the process may still use (the smallest of `MemAvailable`,
the cgroup limit minus its usage, and a stated limit); `forebay.tune` uses a quarter of it per trial by
default, and `forebay.host.limits(cores=, ram_gb=)` states the limits once per process on sandboxes
that hide them. Run heavy jobs in a unit with a memory cap so an overrun kills the job, not the
session: `systemd-run --user -p MemoryMax=8G -p MemorySwapMax=2G ...`.

### The knobs

The speed knobs are fields of [`forebay.Tuning`][forebay.Tuning]'s sections, named `section.field` here
(`loader.threads` is `forebay.Tuning(loader=forebay.tuning.Loader(threads=))`); the window plan's are on `Window`.

| knob | sizes | default | change it when |
|---|---|---|---|
| `loader.max_batches_out` | output buffers per column (device, or host on the CPU), per lane | 4 (+ `2 x prefetch + 2` with prefetch) | your loop keeps batches (raise it by that number); memory is tight and the loop keeps none (lower it: 2 is enough) |
| `loader.lookahead` | batches planned and read ahead; read arena; audio / patches staging regions | 4 | a high-latency store needs more reads in flight; or memory is tight |
| `loader.threads` | decode threads per lane (each keeps its own scratch) | cores | cores are shared, or memory per thread matters (large images) |
| `loader.prefetch` | batches gathered and mapped ahead on helper threads; 2 more lane buffers each | 2 (0 with GIL-bound `.map`) | see above; 0 saves buffers, at some throughput |
| `image.staging_buffers` | image lane: pinned staging regions | 6 | the loop starves the lane (raise, `forebay.tune` measures it) or pinned memory is capped (lower) |
| `image.staging_mb` | the image lane's starting region size (MiB per region) | 0: the batch's output bytes, at least 16 MiB | full frames (clips, PNG) overflow the region |
| `image.read_arena_mb` | the read arena (image lane) | 32 to 256 MiB from the work in flight; 256+ for remote / clips / window plans | many large files per batch (raise it); containers (lower it) |
| `io.max_inflight_mb` | bytes requested and not yet received | 512 | remote stores: about bandwidth x latency |
| `tensor.local_staged_mb`, `tensor.remote_staged_mb` | tensor lane: bytes of chunks staged in flight | 8, 64 | `forebay.tune` finds it; keep local small so chunks stay in cache |
| `pools.decoded_pool_mb` | audio / patches host decoded pool | 0 (off) | rows repeat within the pool's reach (oversampled audio, overlapping patches); `plan_view` shows the hits |
| `video.gpu_pool_mb`, `image.gpu_pool_mb` | GPU decoded pool, VRAM (video; images with a window plan) | 0 (off) | frames or images repeat (keyframe-aligned clips, oversampled rows) and VRAM is spare |
| `video.hybrid_extra_mb` | video hybrid decode: VRAM for output batches the CPU workers decode ahead | 1024 | VRAM is tight (lower) |
| `Window(pool_mb=)`, `block_mb=` | window plan's compressed pool (the arena is `4 x (pool + block) + 2 x block`) | 256, 16 | host memory is short (lower `pool_mb`); blocks are large relative to the pool |

All of them can be set per machine by `forebay.tune` and saved ([Tuning](tuning.md)); `Pipeline.explain()` prints
the tuning in effect.

## Measuring a pipeline

The resident set of the process (`VmRSS` in `/proc/self/status`; `forebay.host.rss_bytes()` reads it) and the GPU memory the
driver attributes to the process (`nvidia-smi --query-compute-apps=pid,used_memory`, which counts the context
as well as pools; `torch.cuda.memory_reserved()` only sees torch's own allocator, not forebay's buffers)
bracket a pipeline. Take the baseline after importing torch and creating its context, so they are not
counted:

```python
--8<-- "snippets/memory_measure.py"
```

```text
one batch: 73 MB ((128, 3, 224, 224) torch.float32)
host RSS      +176 MB
GPU (driver)  +120 MB
```

Batches of 128 images at 224 x 224 (the pipeline on the toy data, with `Normalize` making float32
batches): the lane's staging regions, read arena and decode threads cost 176 MB of host memory and its
output pool, device staging and kernels 120 MB of GPU memory, after 30 steps. Pool buffers are allocated as they
are used, so a loop that returns batches promptly never reaches the cap. These are the toy data's
sizes (10 KB images, so the pinned regions are mostly untouched; see above): re-measure with your own.

The CPU path makes the same accounting visible, because the regions are plain host memory and are
touched as batches pass: each unit of `max_batches_out` there is one more batch-sized region.

```python
--8<-- "snippets/memory_cpu.py"
```

```text
one batch: 18 MB
max_batches_out=1: resident set +409 MB after 41 steps
max_batches_out=4: resident set +465 MB after 41 steps
max_batches_out=16: resident set +685 MB after 41 steps
max_batches_out=4, read_arena_mb=256: resident set +690 MB after 41 steps
```

Twelve more regions of 18 MB account for the 220 MB between the second and third rows, and the arena
raised from its 32 MiB floor to 256 MiB for the last. The rest (409 MB at `max_batches_out=1`) is the
seven staging regions (about 130 MB), the arena and whatever the decode threads and the iteration
allocate; it was not split further. The numbers are for this machine and these settings; they differ on
every setup.
