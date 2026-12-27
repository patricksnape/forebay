# Memory and caching

A batch of 64 images takes up more than the space you see in
`batch["image"]`. While your model uses that array, Forebay may already be
reading compressed files, decoding the next batch and holding finished batches
on the GPU.

To estimate how much memory a pipeline needs, start with [`pipe.resources()`](explain.md).
Account for any batches your loop keeps, too. Keeping a reference to a single
tensor can prevent Forebay from reusing its buffer.

The table below separates the memory used by the pipeline from the operating
system’s page cache. This matters when you size a container because the system
can reclaim cached file pages under memory pressure.

## Where the memory goes

| where | what | grows with | freed |
|---|---|---|---|
| host, read arena | the bytes of reads in flight (compressed files, blocks) | batch size x item size x look-ahead | when the pipeline is closed |
| host, staging regions | decoded pixels or samples on their way to the GPU: pinned on a GPU pipeline, plain host memory on the CPU | batch bytes x regions | when the pipeline is closed |
| host, decoded pool | optional: decoded audio or decompressed volume chunks (`forebay.tuning.Pools(decoded_pool_mb=)`) | what you set | when the pipeline is closed |
| local disk or host, cache | optional: a remote dataset's items (`forebay.tuning.IO(cache_mb=)`), on disk or in host memory (`cache_store`) | what you set | on disk: kept for later runs; in memory: when the process ends |
| GPU, output pools | one buffer per batch in flight, per output column | batch bytes x `max_batches_out`, or the batches your loop keeps if more | when the pipeline is closed |
| GPU, device staging | the source's upload target, the same size as one staging region | batch bytes | when the pipeline is closed |
| GPU, decoded pool | optional: whole decoded images or video frames (`forebay.tuning.Image(gpu_pool_mb=)`, `forebay.tuning.Video(gpu_pool_mb=)`), or decompressed volume chunks and tensor columns (`forebay.tuning.Pools(gpu_pool_mb=)`) | what you set | when the pipeline is closed |
| page cache | every file the pipeline read, for as long as the kernel keeps it | the data read | by the kernel, under pressure |
| page cache, manifest | the rows' locations and labels, decompressed once per machine into `~/.cache/forebay/manifests` and memory-mapped: shared by every process on the machine, not copied into each ([The manifest](manifest.md#how-a-job-reads-the-manifest)) | rows, about 24 bytes each on disk | by the kernel, under pressure |

Pools and regions are created when the pipeline starts iterating and live until that iteration is closed.
A `pipe.steps()` generator closes on `close()` or on garbage collection, so a finished pipeline does not keep
them. Output pools allocate buffers on demand up to their cap, so a loop that returns each batch quickly
uses fewer buffers than the cap.

## Host RAM

**Read arena.** Reads land in an arena of host memory, and the decode threads read from it. For image and
audio pipelines on local files, the arena is sized from the work in flight as
`2 x batch x (lookahead + 2) x mean item bytes`, within 32 to 256 MiB. Remote stores, clips, the other sources
and window plans use 256 MiB or more (the Python stage 512 MiB); a window plan's arena is
`4 x (pool + block) + 2 x block`, as described below. On a GPU the tensor source's arena is pinned.
`forebay.tuning.IO(read_arena_mb=)` overrides the size for every source. The arena is touched when the source starts, so
its full size shows in the resident set at once.

Reads in flight from remote stores are capped separately by `forebay.tuning.IO(max_inflight_mb=)`. The cap
is 512 MiB by default and should be about bandwidth x round-trip time.

**Staging regions.** The image source decodes into `image.staging_buffers` regions, 6 by default. Each region
is at least one batch of output bytes and at least 16 MiB. A region grows to the largest batch it has had
to hold, so bucketed or short-edge pipelines settle at their biggest canvas. Items that do not fit are
decoded into pageable memory and copied, and `explain()` counts them in its "spilled" line.
`forebay.tuning.Image(staging_mb=)` sets the starting size.

On the CPU path the regions are the batches themselves. The source adds `max_batches_out` more regions, one
for each batch your loop may hold, and each is one batch: `3 x B x H x W` bytes plus a small header. A loop
that keeps more batches makes the source add more ([What holding batches costs](#what-holding-batches-costs)).

The other sources keep pinned regions too:

- audio keeps `lookahead + 2` regions of one `float32 [B, C, T]` batch, which is the budget's bound with
  [`Budget`][forebay.Budget];
- boxes of volumes and windows of arrays (a `forebay.Tensor` over a windowed index) keep `lookahead + 2` regions of one batch of boxes and labels, or of
  windows (`loader.lookahead` for boxes, `python.lookahead` for windows), and more with GPU decompression, which
  stages compressed chunks;
- video keeps 3 audio regions when `Video(audio=)` is on;
- the tensor source stages `tensor.local_staged_mb` (8 MiB) or `tensor.remote_staged_mb` (64 MiB) of chunks
  in flight, not whole batches, and decompresses FBZC items on the CPU into pinned regions on a GPU, up to
  `tensor.pinned_mb` (256 MiB);
- decoders (`forebay.Tensor(decoder=)`) decode into pinned regions on a GPU and
  upload each step ahead of the loop, so the steps held ahead also hold device memory (a step's outputs each). The
  pinned regions are sized to the steps held: `(python.lookahead + python.steps_in_flight + 2)` times the largest
  step's bytes so far, or `python.pinned_mb` when set. A step past it is decoded into pageable memory and copied
  once more when uploaded.

!!! note "Pinned memory is counted when it is touched"
    A pinned region is page-locked, so the kernel will not swap it, but the resident set counts its pages
    only once the source has written to them. On the toy data (10 KB images), the default six regions show a
    few MB in `VmRSS`, as `RssShmem` (the driver's mapping), while `staging_buffers=40` shows 660 MB. On
    real data the source touches what it decodes. Budget with the full size,
    `staging_buffers x max(batch bytes, 16 MiB)`, not with what a freshly started pipeline shows.

**Decoded pools.** `forebay.tuning.Pools(decoded_pool_mb=)`, for audio, boxes and windows, is off by default and
takes its full size in host memory when on. What it holds and when it pays is in
[Reuse and caching](reuse.md#decoded-pools-one-decode-several-uses).

## GPU memory

- **Output pools.** Each output column has one device buffer per batch in flight, each the size of one batch,
  up to `loader.max_batches_out` of them (4 by default). Image, video, audio, tensor, box and window sources
  each have their own pools, and a tensor source has one per tensor column. With `loader.prefetch` (2 by
  default, gathered ahead on helper threads) the cap becomes `max_batches_out + 2 x prefetch + 2`, which is
  10. A pipeline of image, token and fixed-shape tensor sources with no stages but `.transform`, `.mosaic`,
  `.heatmaps`, `.mixup` and `.kernel` finishes its batches on the engine's own thread instead, and its cap is
  `max_batches_out + prefetch + 2`, which is 8. Batches waiting ahead count, not only the ones your loop
  holds. A loop that keeps more batches grows the pool beyond the cap ([What holding batches
  costs](#what-holding-batches-costs)). Stages after the source, such as `.transform` and `Normalize`, write
  new arrays outside these pools. A float32 batch after `Normalize` is four times the size of the uint8 one.
- **Device staging.** The source's upload target is the size of one staging region.
- **Video.** The video source keeps a pool of `max_batches_out` decoded batches. Hybrid decode adds up to
  `video.hybrid_extra_mb` (1024 MiB) of extra buffers, and `Video(audio=)` adds audio buffers. A batch is
  `B x T x 3 x H x W` bytes, so clips of 16 frames at 224 x 224 are 2.4 MB each.
- **Decoded pools.** `forebay.tuning.Video(gpu_pool_mb=)` and `forebay.tuning.Image(gpu_pool_mb=)` (for
  window plans) are in MiB of VRAM and off by default
  ([Reuse and caching](reuse.md#decoded-pools-one-decode-several-uses)). Both are fixed-size caches, so set
  them to what you can spare, not to what you want to hold.
- **The CUDA context.** The context and the built-in kernels cost a fixed amount per process and per
  device. On the measured machine, torch's own context was 106 MB in `nvidia-smi`.

### Saving VRAM on video decoding

Each NVDEC session keeps frames in GPU memory. If VRAM is tight, try
`pipe.tuned(forebay.Tuning(video=forebay.tuning.Video(sessions=1)))` before reducing
prefetch. This leaves the batch size and resolution unchanged.

On a Ryzen 5 3600 with an RTX 2060 SUPER, switching from three sessions to one on the
[Wan image and video workload](../examples/t2v_wan.md#throughput) reduced peak VRAM
from **3.36 to 2.53 GiB**. Throughput fell from **497 to 490 samples/s** (1.4%).
Also lowering `loader.max_batches_out` from four to three saved another 0.09 GiB
and reduced throughput to 476 samples/s.

These figures cover the pixel loader alone. Each image or clip counts as one sample.
Rates are medians of three 20-second runs after warm-up, with a fresh process for each
run. VRAM is the highest sampled process usage across the separate memory measurements.
Check both speed and memory on your own clips, especially on GPUs with more NVDEC engines.

## What holding batches costs

Each batch your loop receives is a view of a pool buffer for as long as you hold it. The source cannot reuse
that buffer until you drop the last reference. The batch returns to the pool when the tensor is
garbage-collected or, for DLPack and `export()`, when the consumer releases it.

A loop that lets each batch go out of scope costs nothing extra. Code that keeps batches, such as a trainer
that holds an optimizer step's micro-batches for gradient accumulation, a list of the last N images, a replay
buffer or a logged example, keeps pool buffers. The source makes up to `max_batches_out` buffers (plus those for
prefetched batches) and then reuses the ones you released. When your loop holds every buffer and asks for the
next batch, no buffer can come back first, so the source makes one more and keeps it for later batches. Keeping
batches never stalls the pipeline; it costs one batch of memory (on the device, or on the host on the CPU) for
each batch kept beyond the pool, for as long as the pipeline lives.

To keep that memory out of the pipeline:

- `.clone()` what you keep, which moves it into your own memory (torch's allocator);
- or raise `loader.max_batches_out` by the number of batches you keep, which makes the same buffers from the
  start.

Only the source's own output is pooled. An array made by a stage such as `.transform` or `.map` is not, so
keeping it does not stall the source. It is still your memory, and it grows with what you keep.

`loader.lookahead`, the number of batches planned and read ahead (default 4), does not hold GPU memory
itself. It sizes the read arena (above) and the number of staging regions that the audio, box and video
sources keep (`lookahead + 2`). With hybrid video decode it also adds up to `video.hybrid_extra_mb` of VRAM.

## The page cache

A dataset that fits in free RAM is read from storage once. Forebay reads files with ordinary buffered
ranged reads, not `O_DIRECT`, so everything it reads passes through the OS page cache and stays there until
the kernel needs the memory. The first epoch is cold, with reads from the disk or network filesystem. Later
epochs are warm and need no storage bandwidth. The throughput tables in this
documentation are warm ones ([Performance](../performance/index.md)).

- The cache belongs to the kernel, is shared by every process, and is reclaimable. It does not count
  against your process's resident set. In a container, though, the pages charged to the cgroup count
  towards its limit until they are reclaimed. A container limit does not make a read fail; it makes the
  kernel evict pages, so a dataset larger than the limit is read from storage every epoch, whatever else
  you set.
- Whether the dataset stays warm depends on its size against the free RAM, and this is what
  [priming](priming.md) is for. A primed copy at the training resolution is often an order of magnitude smaller
  than the original JPEGs. `prime_for` prints whether the primed data fits in the page cache.
- Plan the shuffle for the storage ([Shuffling and IO cost](shuffle.md)). A global shuffle of a cold
  dataset larger than the cache reads randomly, while a window plan reads blocks of adjacent rows.
- For measurements, warm the cache the way the real run has it, because `forebay.tune` measures what it
  reads ([Tuning](tuning.md)). `fincore` (from util-linux) shows how much of a file is resident, and
  `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` evicts a file's clean pages for a cold run.

## Window plans' resident pool

A [window plan](shuffle.md#window-plans) holds `pool_mb` (256) of compressed bytes, read `block_mb` (16) at a
time. The source keeps four windows resident: the current one, the one before it (for carried uses), and two prefetching. Its read
arena is therefore

```text
4 x (pool_mb + block_mb) + 2 x block_mb    (at least 256 MiB)
```

With the defaults that is 1.1 GiB of host memory, not 256 MiB.
[`StorageWindow.memory_mb`][forebay.StorageWindow.memory_mb] computes it. The pool is clipped to the dataset's stored
size plus one block, so a small dataset does not pay for a pool it cannot fill.

A smaller arena would deadlock, so you cannot tune the bound below this. To use less memory, lower
`pool_mb`. Each halving roughly halves the arena and costs reuse, because fewer rows sit in the pool.
`forebay.tuning.Image(gpu_pool_mb=)` is the VRAM side, described above.

## Before training: what a pipeline will hold

`pipe.check()` reports a pipeline that does not fit in the free memory, and a loop whose page-locked buffers do not
fit raises a `MemoryError` before it allocates them.

`pipe.resources()` lists every allocation the pipeline's sources will make, before it reads anything but the
manifest. Each source reports the sizes it allocates, worked out by the same code that allocates them, so the
list is what the sources take. Each line gives where the allocation lives (pageable host memory, pinned host
memory, GPU memory or disk), whether it is taken when the pipeline starts or grows to its size, and the
setting that sizes it. The totals are compared with what the machine has free, and the notes say what to
change when a place is short. Call it on the pipeline as it will run, with its output call, since the
device changes the sizes:

```python
--8<-- "snippets/resources.py"
```

```text
resources (at most, while training):
  image read arena       host       34 MB  up front  (io.read_arena_mb)
  image staging regions  pinned    116 MB  up front  (image.staging_buffers, image.staging_mb)
  image device staging   gpu        19 MB  up front  (image.staging_mb)
  image output batches   gpu       193 MB  grows to  (loader.max_batches_out)
totals:
  host      149 MB (of which pinned 116 MB) of 11.35 GB available
  gpu       212 MB of 8.18 GB on the GPU (the model's own memory comes on top)
reads per epoch: 2 MB
- the epoch's 2 MB fits in the page cache beside the pipeline: epochs after the first read from memory
pinned: 116 MB -> 58 MB
```

This is the toy data on a workstation with an RTX 2060 SUPER. A token source lists its read arena, its staging
regions (`loader.lookahead` steps ahead, plus two uploading) and its output batches. A pipeline with several
image columns lists each column as a source of its own (`image <column>`), with its own arena and staging. The output batches are ten buffers: the four of
`max_batches_out`, and six more for the batches that the helper threads gather ahead (`loader.prefetch`). A
pipeline short of pinned memory can compare settings before a run, as the last line does. The report does not
count the interpreter, the model, NVDEC's own decode surfaces or the decode threads' scratch memory.

For a remote dataset the report also models the cache ([Reuse](reuse.md#the-cache-remote-data-kept-locally)).
With `forebay.tuning.IO(cache_mb=)` set, it gives the share of each later epoch that the cache serves. Without
a cache, it says which one to add: a size that holds an epoch's reads, in the store that has room for it
(files on disk; files read straight into GPU memory for a tensor source on a GPU; or RAM). `Pipeline.explain()`
suggests the same cache when the loop waited for data, and `forebay.tune` adds it to its report. Neither turns
it on: the cache is your choice.

## Budgeting a container

Add up the pieces for your pipeline. Every number below is per process, which means per GPU under
`torchrun`.

1. **Interpreter and libraries.** torch alone is about 0.6 GB resident. A CUDA context adds more on the GPU
   side and some host memory.
2. **Staging.** The image source takes `staging_buffers x staging bytes`, which with the defaults is
   `6 x max(batch bytes, 16 MiB)`, plus the other sources' regions above. This memory is pinned: the kernel
   cannot swap it, and in a cgroup it counts in full once touched.
3. **Read arena.** It takes 32 to 256 MiB for local image pipelines, and otherwise 256 MiB or the window
   bound.
4. **Decoded and window pools.** They take whatever you set.
5. **Your loop.** This covers the model, the optimiser, and anything that holds batches.
6. **The page cache.** It is not a limit on the process, but give a dataset that should stay warm room in
   the container's memory, or the epochs after the first are cold again.

`forebay.host.available_ram_bytes()` is what the process may still use: the smallest of `MemAvailable`, the
cgroup limit minus its usage, and a stated limit. By default `forebay.tune` allows a quarter of it per
trial. On sandboxes that hide their limits, `forebay.host.limits(cores=, ram_gb=)` states them once per
process. Run heavy jobs in a unit with a memory cap, so that an overrun kills the job and not the session:
`systemd-run --user -p MemoryMax=8G -p MemorySwapMax=2G ...`.

### The knobs

The speed knobs are fields of the sections of [`forebay.Tuning`][forebay.Tuning], named here as
`section.field`. For example, `loader.threads` is `forebay.Tuning(loader=forebay.tuning.Loader(threads=))`.
The window plan's knobs are on `StorageWindow`.

| knob | sizes | default | change it when |
|---|---|---|---|
| `loader.max_batches_out` | output buffers per column, per source (on the device, or on the host on the CPU), before the source waits for one you release; more when your loop keeps more | 4 (+ `2 x prefetch + 2` with prefetch) | memory is tight and the loop keeps none (lower it: 2 is enough) |
| `loader.lookahead` | batches planned and read ahead; the read arena; audio and box staging regions | 4 | a high-latency store needs more reads in flight; memory is tight |
| `loader.threads` | decode threads per source, each with its own scratch memory | cores | cores are shared, or memory per thread matters (large images) |
| `loader.prefetch` | batches gathered and mapped ahead on helper threads, each costing 2 more source buffers | 2 (0 with a GIL-bound `.map`) | see above; 0 saves buffers at some cost in throughput |
| `image.staging_buffers` | the image source's pinned staging regions | 6 | the loop starves the source (raise it; `forebay.tune` measures it), or pinned memory is capped (lower it) |
| `image.staging_mb` | the image source's starting region size, in MiB per region | 0: the batch's output bytes, at least 16 MiB | full frames (clips, PNG) overflow the region |
| `io.read_arena_mb` | every source's read arena | image and audio: 32 to 256 MiB from the work in flight; otherwise 256 MiB (Python stage 512), more for window plans | many large files per batch (raise it); containers (lower it) |
| `io.max_inflight_mb` | bytes requested and not yet received | 512 | remote stores: about bandwidth x latency |
| `tensor.local_staged_mb`, `tensor.remote_staged_mb` | the tensor source's bytes of chunks staged in flight | 8, 64 | `forebay.tune` finds it; keep the local one small so chunks stay in cache |
| `python.pinned_mb`, `tensor.pinned_mb` | the pinned memory that a decoder, or the tensor source's CPU decompression, decodes into on a GPU | python: sized to the steps held; tensor: 256 | pinned memory is capped (lower it: what does not fit takes one more copy) |
| `pools.decoded_pool_mb` | the host decoded pool for audio, boxes and windows | 0 (off) | rows repeat within the pool's reach (oversampled audio, overlapping boxes); `pipe.view()` shows the hits |
| `pools.gpu_pool_mb` | the GPU pool of decompressed volume chunks, for boxes, or of whole raw tensor columns | 256 MiB for GPU-decompressed boxes, otherwise off | many boxes come from the same volumes, or every tensor row fits, and VRAM is spare; for boxes, leave `pools.decoded_pool_mb` off with it |
| `video.gpu_pool_mb`, `image.gpu_pool_mb` | the GPU decoded pool in VRAM (video; images with a window plan) | 0 (off) | frames or images repeat (keyframe-aligned clips, oversampled rows) and VRAM is spare |
| `video.hybrid_extra_mb` | VRAM for the output batches that the CPU workers decode ahead in hybrid video decode | 1024 | VRAM is tight (lower it) |
| `StorageWindow(pool_mb=)`, `block_mb=` | the window plan's compressed pool (the arena is `4 x (pool + block) + 2 x block`) | 256, 16 | host memory is short (lower `pool_mb`); blocks are large relative to the pool |

`forebay.tune` can set all of them per machine and save the result ([Tuning](tuning.md)), and
`Pipeline.explain()` reports the tuning in effect.

## Measuring a pipeline

Two figures bracket a pipeline's memory. The first is the resident set of the process, `VmRSS` in
`/proc/self/status`, which `forebay.host.rss_bytes()` reads. The second is the GPU memory the driver
attributes to the process, from `nvidia-smi --query-compute-apps=pid,used_memory`. That figure counts the
context as well as the pools, whereas `torch.cuda.memory_reserved()` sees only torch's own allocator, not
Forebay's buffers. Take the baseline after importing torch and creating its context, so that neither is
counted:

```python
--8<-- "snippets/memory_measure.py"
```

```text
one batch: 73 MB ((128, 3, 224, 224) torch.float32)
host RSS      +67 MB
GPU (driver)  +246 MB
```

This is the pipeline on the toy data, with batches of 128 images at 224 x 224 and `Normalize` making
float32 batches. After 30 steps, the source's staging regions, read arena and decode threads cost 67 MB of
host memory, and its output pool, device staging and kernels cost 246 MB of GPU memory. Pool buffers are
allocated as they are used, so a loop that returns batches promptly never reaches the cap, and the GPU figure
differs between runs with how many were in use (180 to 410 MB over seven runs). These sizes are
for the toy data, whose 10 KB images leave the pinned regions mostly untouched (see above), so re-measure
with your own.

The CPU path makes the same accounting visible, because its regions are plain host memory and are touched
as batches pass. Each unit of `max_batches_out` there is one more batch-sized region.

```python
--8<-- "snippets/memory_cpu.py"
```

```text
one batch: 18 MB
max_batches_out=1: resident set +297 MB after 41 steps
max_batches_out=4: resident set +353 MB after 41 steps
max_batches_out=16: resident set +573 MB after 41 steps
max_batches_out=4, read_arena_mb=256: resident set +578 MB after 41 steps
```

Twelve more regions of 18 MB account for the 220 MB between the second and third rows. In the last row the
arena is raised from its 32 MiB floor to 256 MiB, and the resident set grows by those 224 MiB. The rest,
297 MB at `max_batches_out=1`, is the seven staging regions (about 130 MB), the arena, and what the decode
threads and the iteration allocate. Each figure is read while the loop is open: closing it frees the
pipeline's buffers. These
numbers are for one machine and these settings; measure your own.
