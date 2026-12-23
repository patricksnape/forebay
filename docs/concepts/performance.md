# Choosing settings

This page takes you from "my loader is slow" to the setting that fixes it. The defaults suit one GPU fed
from data that can be read at speed: one decode thread per core, a look-ahead of four batches, and a global
shuffle. Other setups spend their time elsewhere, so a different setting matters:

| your setup | what usually binds | first thing to try |
|---|---|---|
| [data fits in RAM or the page cache](#data-that-fits-in-ram-or-the-page-cache) | CPU decode | `forebay.tune`, then `forebay.priming.prime_for` at the training size |
| [local NVMe, larger than RAM](#local-nvme-larger-than-ram) | random reads and over-read | `forebay.priming.prime_for` in plan order, or `Runs` / `Blocks` |
| [object store (S3)](#object-store-s3) | requests per sample | a window plan or a primed copy read in blocks, packed objects |
| [several GPUs](#several-gpus-one-process-per-gpu-torchrun) | cores shared between ranks | one process per GPU, pinned to its cores |
| [several pipelines in one process](#several-models-or-experiments-per-gpu) | cores shared between pipelines | `loader.threads` summing to the cores |
| [no GPU](#a-machine-without-a-gpu) | CPU decode and augmentation | fewer ops, a primed copy, `loader.threads` |

If you start from a symptom rather than a setup, go to [What is slow](#what-is-slow).

Every number comes from the [zoo](../examples/index.md) or the [Performance](../performance/index.md) page
and names its machine. Unless it says otherwise, that is the Performance page's A100 machine: a Modal container
with 16 CPU cores, 64 GiB of RAM and an A100 on PCIe 4. "The desktop" is an RTX 2060 SUPER with 6 cores and 12
threads, on PCIe 3.
Where nothing was measured, the page says so.

## Measure first

Three calls tell you what to change, and none of them needs a training run:

| call | answers | page |
|---|---|---|
| [`plan.view()`][forebay.Plan.view], [`pipe.view()`][forebay.Pipeline.view], [`pipe.tradeoffs()`][forebay.Pipeline.tradeoffs] | how many reads, how many bytes and how mixed a batch is, for each shuffle, before any IO | [Shuffling and IO cost](shuffle.md), [Querying the plan](../guides/plan-view.md) |
| [`pipe.ceiling(step)`][forebay.Pipeline.ceiling] | the speed no loader change can pass, with your training step | [Explain and check](explain.md#the-ceiling) |
| [`pipe.explain()`][forebay.Pipeline.explain] | after a few hundred samples: whether the loop waited for the loader (`loader_bound`), what the loader spent its time on, and what to change | [Explain and check](explain.md) |

`loader_bound` is `False` when the loop waited less than a tenth of the time. The loader then keeps up, and
no setting on this page makes training faster. Some still save CPU, bytes or requests.

## Find the bottleneck, then remove it

Work in a loop: measure, change the one thing that binds, and measure again. Three tools do the work.

=== "Explain"

    **What it does.** After a pipeline has run a few hundred samples, [`pipe.explain()`][forebay.Pipeline.explain]
    compares what each stage did with what this machine can do. The stages are the reads, decode, PCIe
    copies, the GPU's work and your own `.map` stages. It answers two questions: did the training loop
    wait for the loader, and if so, what should change? It returns a
    [`Report`][forebay.explain.Report], which `print` shows:

    - `loader_bound` is `True` when the loop waited for batches, and `False` when the loader kept up, in
      which case no setting makes training faster.
    - `summary` gives the delivered rate, how busy the decode threads were, and where the wait went.
    - `findings` lists what to change, in order of estimated gain. Each finding has the measurement behind it
      (`why`), the exact call or argument that applies it (`do`) and an estimated `gain`.

    ```python
    --8<-- "snippets/explain_report.py"
    ```

    ```text
    --8<-- "snippets/output/explain_report.txt"
    ```

    Reading it (output from the desktop): the loop waited for batches 51% of the time, so the verdict is
    loader-bound. The 12 decode threads were 97% busy, so JPEG decode is the limit, and the first finding
    says what reduces it. The `.transform` stage runs on the engine's thread, 2 batches ahead, so its time is
    not part of the wait. The second finding is to measure this machine's IO knobs, and its `do` line is
    the code that does it.

    On a real pipeline, the findings name the stage that limits it and what to change:

    - CPU JPEG decode: more threads, a primed copy with smaller images, or decode on the GPU.
    - NVDEC: more sessions, shorter GOPs or hybrid decode.
    - Object-store latency: fewer, larger reads.
    - The PCIe link, or a slow `.map`.

    The full description is in [Explain and check](explain.md).

=== "Tune"

    **What it does.** The best values of the loader's runtime knobs depend on the machine: its core count,
    cache sizes, memory and PCIe bandwidth, and the store's latency. [`forebay.tune(pipe)`][forebay.tune]
    measures them with your pipeline instead of guessing. It runs the pipeline in short timed trials and
    sweeps one knob at a time: decode threads, staging buffers, look-ahead, and the IO knobs of the sources
    in the pipeline. Each value gets two runs, and the median counts. A value is kept only if it is at
    least 3% faster than the best so far. A trial that would use more than a quarter of the available RAM
    stops early and is not kept.

    The result is a [`TuneReport`][forebay.tuning.TuneReport], whose `tuning` is the best
    [`forebay.Tuning`][forebay.Tuning] found: a handful of runtime values, saved as JSON and loaded in
    training. The data and the batches do not change.

    ```python
    --8<-- "snippets/tuning_tune.py"
    ```

    ```text
    --8<-- "snippets/output/tuning_tune.txt"
    ```

    Reading it (output from the desktop): the first line gives the start and end rates (+181% here) and the tuning kept. Each line
    below it is one trial, with its median rate, the two runs behind it, and the RAM it added.
    `loader.threads=8` and `image.staging_buffers=3` were kept. Run it once per machine and pipeline
    shape. The full description is in [Tuning](tuning.md).

=== "Prime"

    **What it does.** The plan fixes the order of every read, so the data can be rewritten in that order.
    [`forebay.priming.prime_for(pipe, dataset_dir)`][forebay.priming.prime_for] writes a new dataset for this pipeline in three steps:

    1. **Size and codec.** For each column it chooses the resolution the pipeline actually needs and the
       codec that decodes fastest on this machine, measured on a sample. For random crops the short side is
       about 1.43× the output, so crops keep pixels to choose from. The codec is JPEG on the CPU or GPU, or
       lossless FBZC decompressed on the GPU. Videos are re-encoded with keyframes spaced for the
       pipeline's clips.
    2. **Order.** It writes the rows into a few large objects, in the order the pipeline's epoch reads
       them, so a shuffled epoch becomes long sequential reads instead of one request per file.
    3. **Check.** It decodes sampled rows from the source and from the primed dataset and compares them, by
       PSNR for a lossy transcode and by exact pixels for a lossless one.

    It returns a [`PrimeReport`][forebay.priming.PrimeReport], whose `pipeline` is your pipeline reading the
    primed dataset. Later epochs are still shuffled within the order the primed dataset was written in, and
    each sample is still used once per epoch.

    ```python
    --8<-- "snippets/prime_for.py"
    ```

    ```text
    --8<-- "snippets/output/prime_for.txt"
    ```

    Reading it: the image column was kept at a short side of 320 for 224 crops. The rows went into one
    file in read order, so an epoch that took 256 requests in place, one per file, takes one. The check
    decoded 8 rows at a mean PSNR of 50.2 dB. On a dataset this small the primed dataset is larger than the
    source; what matters is the request count. The full description is in [Priming](priming.md).

## What is slow

Start from what you see. A GPU idle between steps is a loader problem only if the loop waits for batches.
`explain()` reports that wait, and `forebay.trace(trace_path)` shows it on the timeline as `python.wait` (blocked
on the loader) against `python.step` (your step).

| symptom | what it usually is | what to do |
|---|---|---|
| GPU idle between steps, and `explain` says `loader-bound` | the loader is the limit: read the first finding | see the rows below |
| GPU idle, and `explain` says `training-bound` | the loader keeps up; the idle time is in your step (host syncs, small kernels) | profile the step (`forebay.trace`, Nsight); a faster loader gains nothing; `ceiling(step)` |
| CPU at 100 %, decode threads busy | decode-bound ("Image decode is CPU-bound", "Use more decode threads") | `forebay.tune` (threads); [`prime_for`](priming.md) at the training size; `jpeg=forebay.Jpeg.GPU` or `HARDWARE` on a GPU with a JPEG engine; FBZC for PNG; more cores per GPU |
| CPU at 100 %, with many pipelines or ranks on one box | oversubscribed threads: ranks that each see one GPU, or several pipelines at once, each take every core | `forebay.tuning.Loader(threads=cores() // n)`, or pin the affinity per rank ([torchrun](#several-gpus-one-process-per-gpu-torchrun)) |
| CPU at 100 %, in your `forebay.Python` function | the function holds the GIL | `forebay.tuning.Python(threads=)` helps only if the function releases the GIL; move the work to a source, a `.map` or a kernel |
| low read throughput on object storage, with high GET counts | one GET per item | `shuffle=forebay.Runs(k)` or `Blocks`, a window plan, `prime_for`, packed shards; `io.io_limit` |
| a remote dataset, every epoch as slow as the first | each epoch fetches the dataset again | a local cache: `forebay.tuning.IO(cache_mb=, cache_store=)` ([Reuse](reuse.md#the-cache-remote-data-kept-locally)); `pipe.resources()` suggests a size and a store |
| low read throughput, drive busy, bytes read well above bytes used | the read amplification of a global shuffle | prime in plan order; runs or blocks ([`over_read` and `read/use`](#local-nvme-larger-than-ram)) |
| NVDEC at its limit (video) | the decoder engine binds; NVML's decoder % reads about 30 % at saturation on an RTX 2060 SUPER, so use `explain`'s session busy figure | `decode=forebay.VideoDecode.HYBRID`, `forebay.tuning.Video(sessions=)`, `align=forebay.Align.KEYFRAME`, short GOPs, a downscaled copy, a decoded pool ([Video](../guides/video.md)) |
| padding wastes compute (audio) | batches padded to the longest clip | `Plan(batching=forebay.Buckets(seconds=[...]))` or a `forebay.Budget` |
| memory grows, or a container runs out | `loader.lookahead`, `loader.max_batches_out`, staging, read arenas, pools, kept batches | `pipe.resources()` lists each allocation with the setting that sizes it, before a run ([Memory](memory.md#before-training-what-a-pipeline-will-hold)) |
| the first batch takes seconds | planning and source start-up; for video folders, indexing | `explain` reports the time to the first batch; ingest folders once |

Each message `explain` can give is listed, with its fix, in [The findings](#the-findings).

## Data that fits in RAM or the page cache

With the files warm, a read is a copy out of the page cache, so the loader is bound by decode. Index the
data in place and keep the defaults: [`forebay.index.files`](../guides/ingest.md#files-and-folders),
`Plan(shuffle=forebay.Shuffle.GLOBAL)`, and one decode thread per core (`loader.threads`). On the A100
machine most JPEG pipelines of the zoo ran with every core busy and the GPU 37 to 75 % busy: `metric_learning`
used 15.4 of 16 cores as it is and 15.3 primed, `detection_lvis` 15.8 and 15.4. `image_cls_timm` as it is used
8.9, limited by its decode threads, and 15.2 primed.

Before measuring or tuning, warm the cache the way the run will have it, because the sweep measures what it
reads. Then work through the levers in order:

1. **Threads.** `forebay.tune(pipe)` sweeps `loader.threads` from half to one and a half times the cores,
   along with the staging and decode-chunk knobs, and saves the result ([Tuning](tuning.md)). On the A100
   machine, an image pipeline reading a primed dataset ran at 11.1k, 22.2k and 25.2k images/s with 6, 12 and
   16 threads. On the desktop's LVIS run, 6 threads beat 9 or 12, because SMT added nothing at 800 x 1333. The best value
   depends on the machine, which is why it is a runtime knob.
2. **Prime at the training size.** [`forebay.priming.prime_for(pipe, dataset_dir)`](priming.md) rewrites the dataset in the
   order the pipeline reads it, at the resolution it needs (a short side about 1.43x the output for random
   crops), so decode touches fewer pixels. `image_cls_timm` went from 15,102 images/s as it is to 29,179
   primed and tuned, and `metric_learning` from 28,986 to 33,014. `prime_for` prints the primed size: check
   that it still fits in the page cache, or you are in the [next section](#local-nvme-larger-than-ram).
3. **A cheaper codec.** For lossless frames, PNG decode is the CPU cost. `format=forebay.ImageFormat.FBZC`
   decompresses on the GPU instead, and `explain` suggests it. For a deterministic pipeline, without random
   crops, `store=forebay.options.PrimeStore.OUTPUT` stores the output tensors raw. They are read with no decode, at
   PCIe speed, for about 2.5x the bytes of compact FBZC ([Priming](priming.md#what-prime_for-chooses)).
4. **The GPU's decoders.** Set `jpeg=forebay.Jpeg.GPU` or `HARDWARE`
   ([Images](../guides/images.md#decoding-and-resizing)). The desktop's GPU has no hardware JPEG engine,
   and per-image nvJPEG on it was slower than the CPU decode. The engine of an A100 or H100 is where
   `HARDWARE` should pay, but this repository has not measured it.
5. **Reuse decoded images.** With oversampling (weights above 1), a window plan with a GPU decoded pool
   (`forebay.tuning.Image(gpu_pool_mb=)`) keeps decoded images on the GPU. A repeated use cuts a fresh crop
   and flip from the decoded image instead of decoding it again ([Shuffling](shuffle.md#window-plans),
   [Memory](memory.md)).

For the tensor source (latents, embeddings), the limit is the page cache's copy into pinned memory. That copy
runs at about 3.2 GB/s per core, and at most 19.4 GB/s on the desktop. Reaching 12.3 GB/s, 94 % of its
PCIe 3 link, took 4.5 cores. Filling a PCIe 4 link that way takes about 8 cores.

## Local NVMe, larger than RAM

Here reads reach the drive, and a global shuffle makes them random. Each item is one ranged read. The read
scheduler merges two reads when their items are close, but the merged read also fetches the bytes between
them. For local files, close means at most 16 KiB apart; raise `io.coalesce_kb` on a hard disk or a network
filesystem, where a seek costs more than reading the gap. The plan view shows this cost before any IO, as `over_read` in `pipe.view().summary()` and `read/use`
in `tradeoffs()`. On the 256-image toy pack, a global order read 2.1 MB for 1.5 MB of images
([Shuffling and IO cost](shuffle.md#measure-it)), and 11.4 MB with a remote store's 256 KiB gap. On a real dataset the gap grows with the dataset's size.

- **Prime in plan order.** `forebay.priming.prime_for` writes the rows in the order epoch 0 reads them, so a shuffled
  epoch becomes long sequential reads. That took the toy set from 256 GETs to 1, and gives 0.02 to 0.04 GETs
  per sample on the zoo's object-store runs. `batch["row"]` then names primed rows
  ([Priming](priming.md#order)).
- **Runs and blocks for packed data.** `forebay.Runs(k)` and `forebay.Blocks(b, w)` read adjacent items
  together. The price is less independence between the items of a batch. That costs nothing when the storage
  order is random and a lot when it is by class or by video, so check the label mix with `plan.view()`.
- **IO knobs.** `io.io_threads`, `io.part_mb`, `io.io_limit`, `io.max_inflight_mb` and `io.coalesce_kb` are in
  [`forebay.Tuning`][forebay.Tuning]. `forebay.tune` always sweeps `loader.lookahead`, `io.io_threads` and
  `io.part_mb`. If the real run will read cold data, measure with the data cold.
- **What was measured.** On the desktop, `asr_lhotse` read 13 GB of LibriSpeech against a smaller page
  cache. Tuned, it delivered 2,613 samples/s (Lhotse's loader: 1,030/s), bound by FLAC decode rather than by
  the drive. On the A100 machine the data fits in RAM, and the cores still bind (15 of 16, 6,479 against
  Lhotse's 1,561). No
  zoo entry compares a cold NVMe with a warm one for images, so there is no number here for the cost of
  cold random reads. Compare the plan view's request and byte counts instead.

## Object store (S3)

Each GET has a latency and a price, so the number of requests, not the bandwidth, sets the read rate. A
global shuffle of small objects is the worst case. On the ImageNet-500 validation set (50,000 JPEGs in a Lance
dataset, stored in a random order) read from S3 with 20 ms of added latency (local rustfs plus `netem`, no TLS),
on the desktop (12 cores, RTX 2060 SUPER, other jobs running), at batch 256 with a small training step, measured by
`bench/io/read_shapes.py`:

| read shape | images/s | requests per sample |
|---|---|---|
| global shuffle | 1,970 | 0.97 |
| `forebay.Runs(16)`, `Runs(64)`, `Runs(256)` | 4,323, 4,710, 4,651 | 0.28, 0.22, 0.21 |
| `forebay.Blocks(64, 16)` | 4,917 | 0.17 |
| `forebay.Blocks(256, 16)` | 2,837 | 0.60 |
| `forebay.Blocks(256, 16)`, `read_arena_mb=1024` | 4,703 | 0.17 |
| `forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=)` 2, 8, 32 MB | 7,572, 8,188, 8,586 | 0.051, 0.013, 0.008 |
| `forebay.priming.prime_for` copy on the same store, `reads=forebay.Reads.BLOCKS` | 9,893 to 10,056 | 0.007 |
| `forebay.priming.prime_for` copy, `reads=forebay.Reads.ITEMS` | 2,015 to 2,021 | 0.90 to 0.97 |

Every shape kept the batch mix of a global shuffle (the largest class held 1.2% of a batch), because the stored
order is random.

Work through these in order:

**1. Make reads fewer and larger.** If the stored order is random, as `prime_for` and `build_pack` write it, use a window
plan. It was the fastest shape without a copy:

```python
plan = forebay.Plan(
    ds,
    global_batch_size=256,
    window=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=8),
)
```

`forebay.Runs(k)` and `forebay.Blocks(b, w)` are a smaller step. Blocks merge their reads only while a window of them fits
in a quarter of the read arena, which is why `Blocks(256, 16)` needed `read_arena_mb=1024` above. Keep `b * w` times the mean
sample size below `read_arena_mb / 4`.

If the data is stored by class, speaker or video, neighbouring rows are alike, and large reads would fill batches with near
duplicates. Prime it instead.

**2. Prime onto the store.** The copy holds the samples in the order that the plan reads them:

```python
report = forebay.priming.prime_for(pipe, "s3://bucket/primed")
train = report.pipeline
```

On an object store, this pipeline reads the copy in blocks. Reading it item by item would keep one request per sample.

**3. Pack small objects.** With one object per image, every image costs a request, whatever the shuffle. Write a packed
dataset, or index WebDataset shards ([Getting data in](../guides/ingest.md)).

**4. Compare plans before paying for them.** `pipe.tradeoffs()` estimates each plan's requests, speed, cost at S3 prices and
diversity. It ranked the shapes above correctly, but its speeds were 1.1 to 2 times too high, so measure the best few. S3
sustains about 5,500 requests per second per prefix, and `explain` warns when you come close.

**5. Adjust the IO settings to the store.** `forebay.tune` gained 3 to 23 % on tensors over a store with 20 ms latency. Run it
against the real store. The settings that matter are:

| setting | start from |
|---|---|
| `io.io_limit` | the requests you need in flight: latency x requests per second |
| `io.max_inflight_mb` | bandwidth x round-trip time |
| `io.part_mb` | the default, 8 |
| `tensor.remote_window`, `tensor.remote_staged_mb` | latency x bandwidth, for tensor columns |

**6. Store several small values per row.** Small tensors and values are read row by row, and runs, blocks and priming do not
merge them.

**7. Keep the data locally.** From the second epoch on, a cache on disk, in memory or read directly into the GPU replaces the
store:

```python
tuning = forebay.Tuning(io=forebay.tuning.IO(cache_mb=200_000))
```

A cache smaller than the dataset serves about its share of each epoch. `pipe.resources()` suggests a size. forebay never
turns the cache on by itself, because it takes disk or memory ([Reuse](reuse.md#the-cache-remote-data-kept-locally)).

These numbers come only from a local S3-compatible store with added latency. They leave out the CPU cost of
TLS and real S3's per-prefix limits. A folder of videos on S3 is indexed by downloading each object whole
the first time, and `explain` says so. Ingest such folders once ([Video](../guides/video.md)).

## One GPU

Start with the defaults, run `pipe.explain()`, and change what its first finding says. Usually that means, in order:

1. Run `forebay.tune` once, and load its result in training.
2. Prime the dataset, if decoding is the limit. Then tune again, because a tuning fits one machine and one pipeline.
3. Run `pipe.ceiling(step)` to see how much faster training could still get.

```python
tuning = forebay.Tuning.load("tuning.json")
pipe = pipe.to_torch("cuda:0", tuning=tuning)
```

Batches that your loop keeps alive, such as a list of tensors, hold their buffers, and forebay then allocates more
([Memory](memory.md#what-holding-batches-costs)).

## Several GPUs, one process per GPU (torchrun)

Every process builds the same plan with its own rank, and reads its share of each global batch
([Multi-GPU](../guides/multi-gpu.md)). The processes share nothing else, so they compete for the machine's cores. How
forebay divides these depends on how the processes are started:

| each process sees | decode threads by default | what to do |
|---|---|---|
| all GPUs of the machine, as under `torchrun` | the machine's cores divided by the number of ranks on it | nothing |
| only its own GPU (`CUDA_VISIBLE_DEVICES` per rank) | **all** cores, because forebay cannot count the ranks | set the threads |
| only its own GPU, pinned to its own cores, as by SLURM's `--cpu-bind` | its own cores | nothing |
| all GPUs, but pinned to its own cores | its own cores, divided again | set the threads |

To set the threads, pass them in the tuning, or tell forebay which cores the process owns with
`forebay.host.limits(cores=...)`:

```python
loader = forebay.tuning.Loader(threads=cores_for_this_rank)
pipe = pipe.to_torch(local_rank, tuning=forebay.Tuning(loader=loader))
```

Pinning each rank to its own cores was the fastest layout measured (below). Under torchrun, a rank can pin itself
before it builds the pipeline:

```python
import os

cpus = sorted(os.sched_getaffinity(0))
per_rank = len(cpus) // int(os.environ["LOCAL_WORLD_SIZE"])
local_rank = int(os.environ["LOCAL_RANK"])
os.sched_setaffinity(
    0, cpus[local_rank * per_rank : (local_rank + 1) * per_rank]
)
# this rank's share: not divided again among the GPUs it sees
forebay.host.limits(cores=per_rank)
```

To find the per-rank value, run `forebay.tune` on one rank with the real thread budget. Every rank can then
load the one saved `Tuning` profile, which holds `loader.threads` and `loader.lookahead` too. Several
pipelines in one process, such as training and evaluation iterating at the same time, each take the
process's share, so give the second one fewer `loader.threads`.

### Measured on 4 A100s

The machine is a Modal container with 4 A100-SXM4-40GB and 32 cores. The data is ImageNet-500 JPEGs, indexed
in place and warm in the page cache. Each GPU takes 256 images per step at 160 px, and each rank is pinned to
8 cores. The figures are images/s across all GPUs; `bench/train/multigpu.py` measures them.

ResNet-18 training, with DDP on more than one GPU:

| loader | 1 GPU | 2 GPUs | 4 GPUs | slowest waits (p99) |
|---|---|---|---|---|
| forebay | 11,439 | 20,571 | 39,154 | under 2 ms |
| forebay, primed | 11,410 | 20,234 | 38,983 | under 5 ms |
| torch DataLoader, 8 workers per rank | 4,533 | 8,533 | 14,403 | 0.33 to 0.43 s |

The GPUs set forebay's pace here, so priming adds nothing. Its 86 % scaling from 1 to 4 GPUs is lost in
DDP's gradient exchange, not in waiting for data. The torch DataLoader is the limit throughout.

The loader alone, with no model, shows the cores each GPU needs:

- **Throughput follows the cores.** At 4 cores per GPU, each GPU got 6.7k images/s on 1, 2 and 4 GPUs. At 8
  cores per GPU, one GPU got 13.4k, about 1.7k images/s per core.
- **A fully busy machine loses some of that.** With all 32 cores decoding (4 GPUs x 8 cores), each GPU got 8.7k,
  35 % less per core. Up to 16 busy cores the rate per core held. Why it drops is not yet measured.
- **One pinned process per GPU delivered most.** On all 32 cores, four pinned processes delivered 35.0k. One
  process driving all four GPUs (`to_torch([0, 1, 2, 3])`) delivered 30.6k. Four unpinned ranks taking
  forebay's default share of the cores delivered 29.9k. On 16 cores, one process for four GPUs was 6 to 7 %
  behind four pinned processes.

RAM is per process. On the desktop, a process with torch, forebay and a CUDA context held about 0.5 GB
before any loading. The loader itself added about 0.8 GB per GPU at 256 images per step, about the same as
the torch DataLoader with 6 workers (0.75 GB), while delivering 3.5 times the images. One process driving two
GPUs used 1.8 GB against 2.5 GB for two ranks, because it pays the per-process part once. [Memory](memory.md)
describes what the loader holds and how to size it.

What scales with the number of GPUs, and what does not:

- Decode CPU is per GPU. The number of cores per GPU is the lever that the zoo's CPU-bound entries
  (`metric_learning`, `image_cls_timm`, `landmarks_rwsa`) name: "nvJPEG on a hardware JPEG engine, more
  cores".
- NVDEC engines are per GPU: one on an RTX 2060 SUPER, five on an A100. `forebay.tuning.Video(sessions=)`
  is per `forebay.Video` source.
- Each rank reads only its slice, so a shared store sees the union of the reads, not `world_size` copies.
  A shuffle that is cheap on one GPU is as cheap on eight; what grows is the request rate against the store.
- A run stopped on 8 GPUs resumes on 2 from the same `state_dict` (an audio `forebay.Budget` resumes only on
  the world size it was saved on).

## One process, several GPUs

`pipe.to_torch([0, 1, 2, 3])` reads the sources once per device in this process and delivers a list of per-device
batches. By default the devices split the process's cores between them, so four devices on 32 cores get 8
threads each. A `loader.threads` you set is per device. Your loop is one Python thread stepping all the
devices, which is the usual reason to prefer torchrun for more than a couple of GPUs. It also delivered less
than one pinned process per GPU: 6 to 7 % less on half of a 32-core machine, and 12 % less on all of it
([measured](#measured-on-4-a100s)). It saves one process's RAM per extra GPU. The data side is the
same in both ([Multi-GPU](../guides/multi-gpu.md#one-process-several-gpus)).

## Several models or experiments per GPU

Several pipelines in one process work, and they **share nothing**. Each running pipeline has its own
decode threads, staging buffers, IO runtime, output pool and decoded pool, if any. Only two things are
shared: the OS page cache, so a second pipeline over the same files reads from memory rather than the
drive, and the compiled-kernel cache. Two pipelines over the same data each read and decode it.

```python
--8<-- "snippets/performance_two_pipelines.py"
```

```text
VRAM held by a running pipeline: A +182 MB, B +192 MB (batch 64 at 224)
machine threads: 12
A ran 6 decode threads
B ran 6 decode threads
last step, same rows: False
```

What to set:

- **Same data for every model: one pipeline.** Decode and augment once, and step each model on the batch.
  This is the cheapest case and the only one that decodes each sample once.
- **Different data per model** (another seed, another augmentation, or a training and a validation
  pipeline): one pipeline each, with their `loader.threads` summing to about the cores (`cores() // n`, as
  above). A pipeline that is not being iterated holds no threads or buffers. Its sources start when its
  iteration starts and are released when that iteration is closed or collected ([Memory](memory.md)), so
  a validation pipeline costs its resources only while it runs. Close iterators you advance by hand
  (`it = iter(pipe)`; `it.close()`) before the process exits.
- **Budget per running pipeline, not per process.** Host RAM and VRAM add up. The figures above are from the
  toy run; VRAM scales with batch bytes x `max_batches_out` and with the pinned staging
  ([Memory](memory.md)).
- The same plan and seed give the same batches in two pipelines. Different seeds give different orders and
  draws, so two experiments differ only by what you changed.

## A machine without a GPU

Use `.to_numpy()` or `.to_torch("cpu")`, or no output call at all. Every source and built-in stage then runs
on the CPU, and no CUDA is touched ([Where batches go](../getting-started/outputs.md#without-a-gpu)).
`explain()` says that the pipeline ran on the CPU and which GPU paths its sources would take on a GPU, and it
reports the map stages' host time.

```python
--8<-- "snippets/performance_cpu.py"
```

```text
ndarray float32 (32, 3, 64, 64)
[cost] Image decode is CPU-bound
[cost] This pipeline runs on the CPU
[speed] Measure this machine's IO knobs (forebay.tune)
```

The first finding is that decode is CPU-bound. On the CPU, `.transform` runs in Rust over all cores, on a
helper thread 2 batches ahead of the loop, so its time is not part of the loop's wait; it does compete
with the decode threads for the same cores. The levers are those of any CPU-bound pipeline: fewer and cheaper ops, a [primed copy](priming.md) at
the training size so that decode touches fewer pixels, `loader.threads` and `forebay.tune`, and more cores.

[Transforms on the CPU](../guides/augment.md#on-the-cpu) gives measured speeds of the CPU stages. For
example, on the desktop's 12 threads, `.transform` from 256² to 224² runs at 9,100 images/s, and RandAugment
at 9,800. The
zoo has no end-to-end CPU-only entry, so there is no whole-pipeline number. Whatever needs a GPU (your own
Triton kernels, `jpeg=GPU`, NVDEC, the GPU pools) raises an error rather than falling back.

## The findings

This section is a reference: look up a message from `explain` and see what it means and what fixes it.

`explain()` returns [`Finding`][forebay.explain.Finding]s in order of estimated gain. Each has the measurement
behind it (`why`), the call that applies it (`do`), and a [`FindingKind`][forebay.options.FindingKind]:

- `speed` findings are about loader throughput;
- `cost` findings are about CPU, bytes or setup time, not step time;
- `quality` findings are about what the pipeline delivers, not how fast.

When the loop is not waiting, most findings are `cost` or `quality` ones: a faster loader would not make
the step faster.

```python
--8<-- "snippets/performance_findings.py"
```

```text
loader_bound: True | kinds: ['speed', 'cost', 'quality']
[cost   ] gain 1.0  Image decode is CPU-bound
           do: prime at the training size (forebay.priming.prime_for: fewer pixels to decode), jpeg=foreb
[speed  ] gain 1.0  Measure this machine's IO knobs (forebay.tune)
           do: rep = forebay.tune(pipe); rep.tuning.save(PATH); then .to_torch(..., tuning=forebay.Tuning
```

Which findings a toy loop shows varies from run to run. The map-stage finding, for example, appears only
for stages that run on the loop's own thread (a `.map` function, or any stage with
`forebay.tuning.Loader(prefetch=0)`), and only when they take a third of the wait. The table lists every message the code can produce:

| finding (kind) | source | means | fix |
|---|---|---|---|
| Measure this machine's IO knobs (forebay.tune) (speed) | all | the loop waits and the knobs are at their defaults | [`forebay.tune`](tuning.md) |
| Map stages take N% of the loop's wait (speed) | all | host time of stages that run on the loop's thread: a `.map` function, or any stage with `prefetch=0` | run them on helper threads with `forebay.tuning.Loader(prefetch=2)` (identical batches; a `.map` function must be thread-safe); fewer, larger stages; per-sample Python out of `.map`; tokenizer processes (`forebay.tuning.Text(workers=)`); [Custom kernels](../guides/kernels.md) |
| Cache the remote dataset locally (speed) | all | a remote dataset with no cache, and the loop waits: every epoch fetches it again | `forebay.tuning.IO(cache_mb=, cache_store=)`, sized and placed as the finding says ([Reuse](reuse.md#the-cache-remote-data-kept-locally)) |
| This pipeline runs on the CPU (cost) | all | no CUDA device was asked for | [`.to_torch("cuda")`][forebay.Pipeline.to_torch] if there is a GPU |
| Use more decode threads (threads=N) (speed) | image, audio | the decode threads are busy while the loop waits, and cores are free | `forebay.tuning.Loader(threads=N)`, `forebay.tune` |
| Image decode is CPU-bound / Audio decode is CPU-bound (cost) | image, audio | every hardware thread is busy decoding | [prime](priming.md) at the training size; `jpeg=GPU`; PCM instead of FLAC (about 10x cheaper to decode, for 2x the bytes); more cores |
| Store the frames as FBZC and decompress them on the GPU (speed) | image | PNG decode binds | `format=forebay.ImageFormat.FBZC` |
| Near-lossless video would store these frames ~20x smaller (cost) | image | PNG frames, and storage or IO binds | measure with `python -m forebay._storage_probe`, then use HEVC 4:4:4 at CRF 10 and `forebay.ingest.video` |
| N items spilled past the batch's pinned staging (speed) | image | crops are larger than the staging assumed | `forebay.tuning.Image(staging_mb=)` |
| Issue fewer, larger reads (a to b GETs per sample) (speed or cost) | image, audio | requests, not bandwidth, set the rate on object storage | `shuffle=forebay.Runs(k)` or `Blocks`, [prime](priming.md); the finding lists each option's GETs |
| Bucket clips by duration (a % to b % padding) (cost) | audio | zero padding in batches | `Plan(batching=forebay.Buckets(seconds=[...]))`; the finding gives the edges |
| Decode on idle CPU cores too (decode=HYBRID) (speed) | video | NVDEC binds while the CPU is idle | `forebay.Video(decode=forebay.VideoDecode.HYBRID)`, `forebay.tuning.Video(cpu_decoders=N)` |
| Use more NVDEC sessions (sessions=N) (speed) | video | the sessions are busy but mostly not waiting on the engine | `forebay.tuning.Video(sessions=N)` |
| Start clips on keyframes (align=forebay.Align.KEYFRAME) (speed or quality) | video | lead-in decoding before each clip | `Plan(units=forebay.Clips(..., align=forebay.Align.KEYFRAME))`; starts fall on the GOP grid |
| Re-encode with short GOPs (speed or quality) | video | long GOPs cap random access | prime a re-encoded copy: `forebay.prime(..., transcode={"media": forebay.writer.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe)})` |
| Store a downscaled copy (speed) | video | the sources are much larger than the output | re-ingest or prime downscaled |
| Pre-crop the videos to the crop regions (speed) | video | whole frames are decoded for small crops | crop while ingesting, or store frames as JPEG rows, read as clips with `Plan(units=forebay.Clips(..., group=, crop=))` and `forebay.Image` |
| Turn on the decoded pool (speed) | video | several units decode the same clip | `forebay.tuning.Video(gpu_pool_mb=)` |
| Ingest the folder once into a packed dataset (speed or cost) | video | the videos are indexed on the fly on each run | `forebay.ingest.video` |
| N clips shorter than requested; N items skipped / replaced (quality) | video | problems in the data | `short=forebay.Short.SKIP`; `pipe.failed_samples()` |
| Decompress on the GPU (or add workers); Reading binds (workers idle); The PCIe link binds (speed or cost) | boxes | CPU decompression, the reads, or the link binds | `decompress=forebay.Decompress.GPU`; `StorageWindow(reuse=per_row)`; a smaller dtype |
| The PCIe link binds; Read more items at once; The store's throughput binds; Latency binds the reads; Tensors are small for object storage (speed or cost) | tensor | the link, concurrency, the store or the request size binds | `io.io_limit`; `forebay.tune` (`loader.lookahead`, `tensor.remote_window`); store several items per row; a nearer store or a local copy |
| More threads for the per-sample function; Reads bind (speed) | `forebay.Python` | its threads are saturated, or the reader is | `forebay.tuning.Python(threads=)`; `StorageWindow` or `Runs` |

The order follows an estimated gain, capped at the ceiling when `ceiling(step)` has been measured. Trust the
order, and treat the magnitudes as rough ([Limits](explain.md#limits)).
