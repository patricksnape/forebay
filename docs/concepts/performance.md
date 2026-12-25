# Choosing settings

If training seems slow, first find out how long the model waits for a batch.
A busy CPU or an idle GPU alone can't tell you where the time went.

## Measure first

Run a few hundred samples through your usual training loop, then call
`print(pipe.explain())`. The [report](explain.md#explain) separates the time
to the first batch from the time spent waiting during training.

| What the report says | What to try next |
|---|---|
| `training-bound` | Profile the training step. Check for host synchronisation or many small GPU operations. |
| `loader-bound` | Read the first finding. It names a likely cause of the wait and suggests a change. |
| `undetermined` | The GPU was still busy while the loop waited. Measure the step with [`pipe.ceiling(train_step)`](explain.md#the-ceiling). |
| Only the first batch is slow | Check the time spent opening sources and building indexes. For video folders, [save an index](../guides/video.md#save-an-index-for-later-runs). |

Forebay reports `loader-bound` when the loop spends more than 10% of its time
waiting after startup. To see where waits occur, [record a trace](explain.md#trace-and-debug)
and compare `python.wait` with `python.step`.

## Find the bottleneck, then remove it

For example, in the [image pipeline](explain.md#explain) on a Ryzen 5 3600
with an RTX 2060 SUPER, the loop waited for batches 83% of the time. The 12
decode threads were 99% busy. With little spare CPU capacity,
a useful next experiment is to reduce the number of pixels decoded.

1. **Choose one change.** [Tune the pipeline](tuning.md#the-smallest-tune)
   to try different thread counts or buffers. If the images are much larger
   than the model inputs, try [priming a copy](priming.md#priming-in-one-call)
   at the training size.
2. **Measure again.** Keep the model, batch size and cache conditions the same.
   Compare samples per second through the model and the time spent waiting.
   If you changed the stored data or shuffle, check the
   [image quality](priming.md#checking-a-prime) and [batch mix](../guides/plan-quality.md).
3. **Decide when to stop.** [`pipe.ceiling(train_step)`](explain.md#the-ceiling)
   repeats your training step on cached batches. If the full run is already
   close to that rate, reducing the loader's CPU or memory use may be more
   useful than trying to make it faster.

## What is slow

| Symptom | First check |
|---|---|
| Image decoding keeps the CPU busy | [Check the number of decode threads and the image resolution](#data-that-fits-in-ram-or-the-page-cache). |
| A local drive reads far more bytes than the model uses | [Compare the requested and fetched bytes](#local-nvme-larger-than-ram). |
| The object store receives many small requests | [Check how many samples share a file](#object-store-s3). |
| Later epochs keep fetching the same files | [Size a local cache](#reuse-remote-data). |
| Adding GPUs barely improves throughput | [Check how many CPU cores each process sees](#several-gpus-one-process-per-gpu-torchrun). |
| Two experiments slow each other down | [Divide the CPU cores between active pipelines](#several-models-or-experiments-per-gpu). |
| Memory use grows during training | [Look for batches still held by the loop](memory.md#what-holding-batches-costs). Check [`pipe.resources()`](memory.md#before-training-what-a-pipeline-will-hold) for buffer and pool sizes. |
| The video decoder is busy | [Check the session count and how many extra frames each clip requires](#video-decoding). |
| Audio batches contain a lot of padding | [Group clips by duration or use a time budget](../guides/audio.md#budget-batching). |
| A Python function takes most of the time | [Check where it runs](#custom-functions-and-transfers) before adding threads. |

For a particular message from `explain()`, look it up in [The findings](#the-findings).
For device settings, see [one GPU](#one-gpu), [one process driving several GPUs](#one-process-several-gpus)
or [CPU only](#a-machine-without-a-gpu).

The measurements below use two machines unless stated otherwise. The desktop has a
Ryzen 5 3600 (6 cores, 12 threads), an RTX 2060 SUPER and PCIe 3. The single-A100
runs use a Modal container with 16 CPU cores, 64 GiB of RAM and PCIe 4. See the
[workloads and measurement method](../performance/index.md#method).

## Data that fits in RAM or the page cache

When the operating system can serve files from memory, decoding often takes
longer than reading. [Index the files in place](../guides/ingest.md#files-and-folders)
and start with the default global shuffle. Warm the cache before timing if
that is how the training job will run.

| If the report shows… | Try this |
|---|---|
| Busy decode threads and spare cores | Run [`forebay.tune(pipe)`](tuning.md) to compare thread counts and staging buffers. |
| Busy cores decoding large images | [Prime at the training size](priming.md#what-prime_for-chooses). Check that the new copy still fits in memory. |
| Most of the time goes into PNG decoding | Try `format=forebay.ImageFormat.FBZC` for lossless GPU decompression. For fixed transforms, storing output tensors with `forebay.options.PrimeStore.OUTPUT` trades space for less decoding. |
| Spare GPU capacity during JPEG decoding | Compare [`jpeg=forebay.On.GPU` and `jpeg=forebay.On.HARDWARE`](../guides/images.md#decoding-and-resizing) with CPU decoding on your machine. |
| Frequent repeats of the same image | Try a [window plan](shuffle.md#window-plans) with `forebay.tuning.Image(gpu_pool_mb=...)`. Each repeat can take a fresh crop from the decoded image. |

<details markdown="1">
<summary>How thread count, image size and storage affected throughput</summary>

On the A100 machine, a primed image pipeline delivered 11.1k, 22.2k and
25.2k images/s with 6, 12 and 16 threads. On the desktop, six threads beat
nine or twelve for 800 × 1333 LVIS images. Per-image nvJPEG was slower than
CPU decoding on that GPU, which has no hardware JPEG engine.

On the A100 machine, the `metric_learning` and `detection_lvis` pipelines used
15.4 and 15.8 of 16 cores on the original data, and 15.3 and 15.4 after priming.
`image_cls_timm` went from 8.9 to 15.2 cores. The GPU was 37–75% busy across
the JPEG workloads.

| A100 workload | Original images/s | Primed and tuned images/s |
|---|---|---|
| `image_cls_timm` | 15,102 | 29,179 |
| `metric_learning` | 28,986 | 33,014 |

For random crops, priming uses a short side about 1.43 times the output size.
For deterministic transforms, raw output tensors took about 2.5 times the
space of compact FBZC in the [priming comparison](priming.md#what-prime_for-chooses).

For embeddings and latents, copying from the page cache into pinned memory
reached about 3.2 GB/s per core and 19.4 GB/s overall on the desktop.
Reaching 12.3 GB/s (94% of its PCIe 3 link) took 4.5 cores.

</details>

## Local NVMe, larger than RAM

When the dataset exceeds the page cache, scattered reads reach the drive.
Forebay can merge nearby reads in the same file by also fetching the bytes
between them. Check `over_read` in `pipe.view().summary()` or `read/use` in
[`pipe.tradeoffs()`](explain.md#tradeoffs) to see what that costs.

For example, a global shuffle of the [256-image pack](shuffle.md#measure-it)
fetched 2.1 MB for 1.5 MB of images with a local gap limit of 16 KiB. With
the remote limit of 256 KiB, it fetched 11.4 MB.

- If the drive spends most of its time seeking, compare larger values of
  `io.coalesce_kb`. Measure how many extra bytes each setting reads.
- For packed files, try `forebay.Runs(k)` or `forebay.Blocks(b, w)`. If nearby
  rows share a class or video, [check the mix](../guides/plan-quality.md).
- For a dataset you read repeatedly, [prime in plan order](priming.md#order)
  to put the rows for the first epoch together. `batch["row"]` then identifies
  rows in the primed copy.

Test with a cold cache if the real job will read cold data. On the desktop,
the tuned `asr_lhotse` pipeline read 13 GB of LibriSpeech with a smaller page
cache. It delivered 2,613 samples/s against Lhotse's 1,030. Even with reads
reaching the drive, FLAC decoding limited this run. On the A100 machine the
data fit in RAM and decoding still occupied 15 of 16 cores (6,479 samples/s
against 1,561). These audio results don't measure the cold-cache penalty for
images.

## Object store (S3)

Check `pipe.view().summary()["gets_per_sample"]` first. A value near 1 means
each sample costs about one request. How you reduce that number depends on
the layout of the files.

### One object per image

Changing the shuffle alone leaves you with one request per file. [Pack the
images or index WebDataset shards](../guides/ingest.md), or use
[`prime_for`](priming.md) to write a copy in plan order. For example, with
an existing image pipeline and a writable S3 prefix, use the returned
pipeline to read the copy in blocks.

```python
report = forebay.priming.prime_for(pipe, "s3://bucket/primed")
train = report.pipeline
```

For a folder of videos on S3, initial indexing can download each object in
full. [Save the video index](../guides/video.md#save-an-index-for-later-runs)
so future runs can reuse it.

### Many images in each object

If the images are already in random order, try a [storage window](shuffle.md#window-plans)
to read larger blocks. For a dataset `ds`, the following plan uses an 8 MiB
block and a 256 MiB pool.

```python
plan = forebay.Plan(
    ds,
    global_batch_size=256,
    shuffle=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=8),
)
```

You can also try `Runs` or `Blocks`. For `Blocks(b, w)`, keep `b * w` times
the mean sample size below one quarter of `io.read_arena_mb` in the same
units. Larger windows can prevent the loader from combining reads.

If nearby rows come from the same class, speaker or video, fetching them
together can change which examples share a batch. Compare diversity and
request counts with `pipe.tradeoffs()`, then measure the most promising
plans. For small tensors, consider storing several values per row. The
tensor source reads each row separately.

<details markdown="1">
<summary>Compare requests and throughput on ImageNet-500</summary>

On the desktop, `bench/io/read_shapes.py` read 50,000 randomly ordered JPEGs
from a Lance dataset. The run used batches of 256 and a small training step.
The local rustfs store had 20 ms of added latency, with no TLS or S3 prefix
limits. Other jobs were running on the machine.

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

The largest class accounted for 1.2% of a batch in these runs. Reading blocks
from the primed copy reduced requests to 0.007 per sample. Reading the same
copy one item at a time brought the count back to nearly one per sample.
`tradeoffs()` ranked the alternatives correctly but overestimated their
throughput by a factor of 1.1 to 2.

</details>

### Adjust the number of requests in flight

Multiply the request rate you need by the latency in seconds. For example,
at 20 ms per request, sustaining 1,000 requests/s requires about 20 requests
in flight. Use that as a starting point for `io.io_limit` and measure on the
store you use for training.

| Setting | Starting point |
|---|---|
| `io.max_inflight_mb` | Bandwidth in MiB/s times round-trip time in seconds |
| `io.part_mb` | The default of 8 MiB |
| `tensor.remote_window`, `tensor.remote_staged_mb` | Enough staged tensor data to cover a round trip |

### Reuse remote data

If later epochs fetch the same files again, [cache the data locally](reuse.md#the-cache-remote-data-kept-locally).
`pipe.resources()` suggests a cache size. Allow enough disk or memory for
the cache before enabling it.

```python
tuning = forebay.Tuning(io=forebay.tuning.IO(cache_mb=200_000))
```

Apply this setting with `pipe.tuned(tuning)`. Check `pipe.stats()["io"]` for
cache hits and bytes fetched in the next epoch.

## One GPU

If the report suggests tuning, run [`forebay.tune(pipe)`](tuning.md#the-smallest-tune)
once on the training machine. The tuning example saves the chosen settings in
`data/tuning.json`. Apply them to an existing pipeline with
`pipe.tuned(forebay.Tuning.load("data/tuning.json"))`.

Tune again if you change the stored format or image resolution. The number of
threads that worked for the original images may be too high for a primed copy.

## Several GPUs, one process per GPU (torchrun)

Each [rank](../guides/multi-gpu.md) reads its own slice of the batch. The ranks
share the machine's CPU cores. If every rank tries to use every core, adding
GPUs can slow down decoding.

For example, suppose four ranks share 32 cores. Each needs about eight decode
threads to start with. Check which devices and cores each rank can see.

| What each rank sees | Default decode threads in this example | What to do |
|---|---|---|
| Four GPUs and all 32 cores | 8 | Try the default. |
| One GPU and all 32 cores | 32 | Set the thread count per rank. |
| One GPU and eight assigned cores | 8 | Try the default. |
| Four GPUs and eight assigned cores | 2 | Tell Forebay that the cores have already been divided. |

Set `forebay.tuning.Loader(threads=8)` for a specific loader, or call
`forebay.host.limits(cores=8)` before building the pipeline to give Forebay
the CPU budget for the whole process. Tune one rank with that budget, then
load the same profile on ranks with equivalent hardware and CPU allocation.

<details markdown="1">
<summary>Assign CPU cores to each rank on Linux</summary>

If your scheduler already assigns cores, keep that assignment. Otherwise,
when all ranks start with the same CPU affinity and there is at least one
core per rank, you can divide the available CPUs before building the pipeline.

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

</details>

### Measured on 4 A100s

On a Modal container with four A100-SXM4-40GB GPUs and 32 CPU cores, each
rank used eight assigned cores. The run trained ResNet-18 on ImageNet-500
JPEGs already in the page cache. Each GPU processed 256 images per step at
160 pixels. The benchmark used DistributedDataParallel for multiple GPUs.
The rates below are images per second across all GPUs.

| loader | 1 GPU | 2 GPUs | 4 GPUs | slowest waits (p99) |
|---|---|---|---|---|
| Forebay | 11,439 | 20,571 | 39,154 | under 2 ms |
| Forebay, primed | 11,410 | 20,234 | 38,983 | under 5 ms |
| torch DataLoader, 8 workers per rank | 4,533 | 8,533 | 14,403 | 0.33 to 0.43 s |

Even at four GPUs the wait for a batch was under 2 ms at the 99th percentile
with the original images. Priming brought little benefit for this training run.

<details markdown="1">
<summary>Compare CPU allocation and memory use</summary>

With the model removed, `bench/train/multigpu.py` measured the following
loader rates on the same machine.

| Layout | Images/s across four GPUs |
|---|---|
| One process per GPU, eight assigned cores each | 35,000 |
| One process driving all four GPUs | 30,600 |
| One process per GPU with the default CPU allocation and no pinning | 29,900 |

With four cores per GPU, each GPU received 6,700 images/s on one, two and
four GPUs. With eight cores per GPU, a single GPU received 13,400 images/s.
When all 32 cores were busy, the rate fell to about 8,700 images/s per GPU.

Budget for each process as well as each loader. On the desktop, a process
with PyTorch, Forebay and a CUDA context used about 0.5 GB before loading
data. A loader added about 0.8 GB per GPU for batches of 256. One process
driving two GPUs used 1.8 GB against 2.5 GB for two processes.
[Memory](memory.md) explains which allocations depend on batch size.

</details>

## One process, several GPUs

`pipe.to_torch([0, 1, 2, 3])` returns a list of four batches at each step.
The devices share the process's cores by default. With 32 available cores,
each GPU gets eight decode threads. An explicit `loader.threads` setting
applies to **each device**.

A single process saves memory, but one Python thread drives all the devices.
Compare [the measured layouts](#measured-on-4-a100s) and
[inspect the slices](../guides/multi-gpu.md#one-process-several-gpus)
before choosing how to launch a job.

## Several models or experiments per GPU

If two models should see identical inputs, pass the same batch to both.
That way you decode and transform each sample once.

For different seeds or transforms, use separate pipelines. Each active
pipeline has its own threads, staging buffers and pools. The operating system
can cache the files for both, but each pipeline still decodes its own images.
Divide the available cores between the pipelines that run concurrently.

<details markdown="1">
<summary>Share a 12-thread machine between two image pipelines</summary>

This example uses the [tutorial images](../getting-started/first-pipeline.md),
PyTorch and one CUDA GPU. It assigns half the threads to each pipeline and
measures the extra GPU memory each one holds.

```python
--8<-- "snippets/performance_two_pipelines.py"
```

```text
VRAM held by a running pipeline: A +68 MB, B +192 MB (batch 64 at 224)
machine threads: 12
A ran 6 decode threads
B ran 6 decode threads
last step, same rows: False
```

On the desktop, both pipelines used six decode threads. Their different seeds
gave them different rows. Memory readings vary with the allocator and other
work on the GPU.

</details>

A pipeline starts its sources when iteration begins. If you advance an
iterator by hand, call `it.close()` when you finish. A validation pipeline
only needs a share of the cores while it runs. Remember to budget for
[batches you keep](memory.md#what-holding-batches-costs) after iteration.

## A machine without a GPU

Use `.to_numpy()` or `.to_torch("cpu")` for a [CPU pipeline](../getting-started/outputs.md#without-a-gpu).
The CPU handles both decoding and [transforms](../guides/augment.md#on-the-cpu).
If the two compete for cores, compare decode thread counts with `forebay.tune`.
For expensive crops, try a smaller primed copy.

```python
--8<-- "snippets/performance_cpu.py"
```

```text
ndarray float32 (32, 3, 64, 64)
[cost] This pipeline runs on the CPU
[speed] Measure this machine's IO knobs (forebay.tune)
```

The desktop run produced 32 RGB images of 64 × 64 pixels. The CPU message
describes the selected device. Check the other findings for operations that
took time in your run. GPU-specific features such as Triton kernels, NVDEC
and GPU pools require a CUDA device.

## The findings

[`pipe.explain()`][forebay.Pipeline.explain] orders its findings by estimated
gain. Start with the measurement in `why` and the suggestion in `do`. If
you have measured the [ceiling](explain.md#the-ceiling), Forebay caps the
estimated gains at that rate.

| Kind | What to check |
|---|---|
| `speed` | How long the loop waits for batches |
| `cost` | CPU use, bytes read or startup time, even if the loader keeps up |
| `quality` | Which samples and frames the model receives |

<details markdown="1">
<summary>Read the findings from Python</summary>

Run this example with the tutorial images and PyTorch on a CUDA GPU.
The example uses a small calculation in place of a training step so that
the loop spends time waiting for data.

```python
--8<-- "snippets/performance_findings.py"
```

```text
loader_bound: True | kinds: ['speed', 'cost', 'quality']
[cost   ] gain 1.0  Image decode is CPU-bound
[speed  ] gain 1.0  Measure this machine's IO knobs (forebay.tune)
```

These findings came from the desktop. Their order and estimated gains can
vary between runs. See [Limits](explain.md#limits) for how to interpret them.

</details>

### Image and audio decoding

| Finding | What to try |
|---|---|
| Use more decode threads | Increase `forebay.tuning.Loader(threads=...)` if cores are free. |
| Image decode is CPU-bound | [Reduce the stored size or try a GPU decoder](#data-that-fits-in-ram-or-the-page-cache). |
| Audio decode is CPU-bound | Compare PCM with FLAC if you can afford the extra storage. |
| Store the frames as FBZC | Compare GPU decompression with decoding lossless PNGs on the CPU. |
| Near-lossless video would store these frames more compactly | Measure with `forebay video-savings` before converting frames to [video](../guides/video.md). |
| Items spilled past the pinned staging buffers | Increase `forebay.tuning.Image(staging_mb=...)` for larger crops. |
| Bucket clips by duration | Use the suggested bucket edges to [reduce padding](../guides/audio.md#budget-batching). |

### Video decoding

Use the decoder session activity in `explain()` to check whether NVDEC is busy.
On the desktop's RTX 2060 SUPER, NVML reported about 30% decoder use even
at saturation.

| Finding | What to try |
|---|---|
| Decode on idle CPU cores too | Use `forebay.Video(decode=forebay.VideoDecode.HYBRID)` and adjust `forebay.tuning.Video(cpu_decoders=...)`. |
| Use more NVDEC sessions | Increase `forebay.tuning.Video(sessions=...)` for this video source. |
| Start clips on keyframes | `align=forebay.Align.KEYFRAME` reduces extra decoding but limits possible clip starts. |
| Re-encode with short GOPs | [Shorten the interval between keyframes](../guides/video.md#gop-the-biggest-lever-for-random-access) for more flexible random access. |
| Store a downscaled copy or pre-crop the videos | Reduce the number of pixels decoded. You can also [store clips as frames](../guides/clips.md). |
| Turn on the decoded pool | Use `forebay.tuning.Video(gpu_pool_mb=...)` when several samples use the same clip. |
| Ingest the folder once | Save the media index or pack the files with `forebay.ingest.video`. |
| Clips shorter than requested or items skipped | Inspect `pipe.failed_samples()`. Check how `short=forebay.Short.SKIP` affects sample selection. |

### Custom functions and transfers

| Finding | What to try |
|---|---|
| Map stages take much of the loop's wait | Combine small stages. For thread-safe functions, try `forebay.tuning.Loader(prefetch=2)`. Move per-sample work to a [source or kernel](../guides/kernels.md). |
| More threads for the per-sample function | Increase `forebay.tuning.Python(threads=...)` if the function releases Python's global interpreter lock. |
| Measure I/O settings or read more items at once | Run [`forebay.tune`](tuning.md) against the training store. For remote tensors, check `tensor.remote_window`. |
| Issue fewer, larger reads or cache the dataset | [Compare request counts, storage layout and cache size](#object-store-s3). |
| The PCIe link limits throughput | Try a smaller dtype if the model allows it. For compressed volumes, compare `decompress=forebay.On.GPU` with CPU decompression. |
| Reading limits throughput while workers are idle | Compare the local and remote read rates. For small tensors, group several values into a row. |
