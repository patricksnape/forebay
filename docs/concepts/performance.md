# Choosing settings

forebay's defaults are chosen for one GPU fed from data that is readable at speed: one decode thread per core,
a look-ahead of four batches, a global shuffle. What changes with your setup is where the time goes, and so
which setting matters. This page goes through the common setups, says what binds in each and what to set,
then lists the symptoms of a slow input and the finding or setting that answers each. Every number is from
the [zoo](../examples/index.md) or the [Performance](../performance/index.md) page and names the machine
(an RTX 2060 SUPER, 6 cores / 12 threads, unless said otherwise); where nothing was measured the page says so.

## Measure first

Three calls say what to change, none of them needs a training run:

| call | answers | page |
|---|---|---|
| [`pipe.plan_view()`][forebay.Pipeline.plan_view], [`pipe.tradeoffs()`][forebay.Pipeline.tradeoffs] | how many reads, how many bytes, how mixed a batch is, for each shuffle, before any IO | [Shuffling and IO cost](shuffle.md), [Querying the plan](../guides/plan-view.md) |
| [`pipe.ceiling(step)`][forebay.Pipeline.ceiling] | the speed no loader change can pass, with your training step | [Explain and check](explain.md#the-ceiling) |
| [`pipe.explain()`][forebay.Pipeline.explain] | after a few hundred samples: did the loop wait for the loader (`loader_bound`), what the loader spent its time on, what to change | [Explain and check](explain.md) |

If the loop waited less than a tenth of the time (`loader_bound` is `False`), the loader keeps up and none of
the settings below make training faster. They can still save CPU, bytes or requests.

## Find the bottleneck, then remove it

The loop the rest of this page follows: measure, change the one thing that binds, measure again.

=== "Explain"

    **What it does.** After a pipeline has run a few hundred samples, [`pipe.explain()`][forebay.Pipeline.explain]
    compares what each stage did (reads, decode, PCIe copies, the GPU's work, your own `.map` stages)
    with what this machine can do, and answers two questions: did the training loop wait for the loader,
    and if so, what to change. It prints a report and returns a [`Report`][forebay.explain.Report]:

    - `loader_bound`: `True` when the loop waited for batches, `False` when the loader kept up (then no
      setting makes training faster);
    - `summary`: the delivered rate, how busy the decode threads were, where the wait went;
    - `findings`: what to change, most valuable first, each with the measurement behind it (`why`), the
      exact call or argument that applies it (`do`) and an estimated `gain`.

    ```python
    --8<-- "snippets/explain_report.py"
    ```

    ```text
    --8<-- "snippets/output/explain_report.txt"
    ```

    Reading it: the loop waited for batches 65% of the time, so the verdict is loader-bound. The 12 decode
    threads were 62% busy, so decode is not saturated, and the one finding is to measure this machine's IO
    knobs, with the line of code that does it. On a real pipeline the findings name the stage that binds:
    CPU JPEG decode (use more threads, bake smaller, decode on the GPU), NVDEC (more sessions, shorter
    GOPs, hybrid decode), the PCIe link, object-store latency (fewer, larger reads), or a slow `.map`.
    Full description: [Explain and check](explain.md).

=== "Tune"

    **What it does.** The best values of the loader's runtime knobs depend on the machine: core count, cache
    sizes, memory and PCIe bandwidth, and the store's latency. [`forebay.tune(pipe)`][forebay.tune] measures
    them with your pipeline rather than guessing. It runs the pipeline in short timed trials and sweeps one
    knob at a time (decode threads, staging buffers, look-ahead, the IO knobs of the lanes in the pipeline),
    two runs per value, taking the median. A value is kept only if it is at least 3% faster than the best so
    far, and a trial that would use more than a quarter of the available RAM stops early and is not kept. It
    returns a [`TuneReport`][forebay.tuning.TuneReport] whose `tuning` is the best
    [`forebay.Tuning`][forebay.Tuning] found: a handful of runtime values, saved as JSON and loaded in training.
    Nothing about the data or the batches changes.

    ```python
    --8<-- "snippets/tuning_tune.py"
    ```

    ```text
    --8<-- "snippets/output/tuning_tune.txt"
    ```

    Reading it: the first line is the start and end rate (+181% here) and the tuning kept; each line below is
    one trial with its median rate, the two runs behind it, and the RAM it added. `loader.threads=8` and
    `image.staging_buffers=3` were kept. Run it once per machine and pipeline shape.
    Full description: [Tuning](tuning.md).

=== "Bake"

    **What it does.** Because the plan fixes the order of every read, the data can be rewritten in that
    order. [`forebay.bake_for(pipe, out)`][forebay.bake_for] writes a new dataset for this pipeline:

    1. **Size and codec.** It chooses, per column, the resolution the pipeline actually needs (for random
       crops, a short side about 1.43× the output, so crops keep pixels to choose from) and the codec that
       decodes fastest on this machine, measured on a sample (JPEG on the CPU or GPU, or lossless FBZC
       decompressed on the GPU). Videos are re-encoded with keyframes spaced for the pipeline's clips.
    2. **Order.** It writes the rows in the order the pipeline's epoch reads them, into a few large objects,
       so a shuffled epoch becomes long sequential reads instead of one request per file.
    3. **Check.** It decodes sampled rows from the source and the bake and compares them (PSNR for a lossy
       transcode, exact pixels for a lossless one).

    It returns a [`BakeReport`][forebay.bake.BakeReport]; `report.pipeline` is your pipeline reading the
    bake. Later epochs are still shuffled, within the order the bake wrote, and each sample is still used
    once per epoch.

    ```python
    --8<-- "snippets/bake_for.py"
    ```

    ```text
    --8<-- "snippets/output/bake_for.txt"
    ```

    Reading it: the image column was kept at a short side of 320 for 224 crops; the rows went into one file
    in read order, so the epoch that took 256 requests in place (one per file) takes one; the check decoded 8
    rows at a PSNR of 55 dB. On a dataset this small the bake is larger than the source; the point is the
    request count. Full description: [Baking](bake.md).

## Data that fits in RAM or the page cache

Index in place and leave everything at its defaults: [`index_files`](../guides/ingest.md#files-and-folders),
`Plan(shuffle=forebay.Shuffle.GLOBAL)`, `threads` one per core. With the files warm, reads cost a copy out of the
page cache, and the loader is bound by decode: on the benchmark box every JPEG pipeline of the zoo ran with
all cores busy and the GPU 20 to 60 % busy (`image_cls_timm` 7.5 cores as-is, 11.3 baked; `metric_learning`
6.6 and 11.5 of 12), so the order of levers is:

1. **Threads.** `forebay.tune(pipe)` sweeps `threads` (half to one and a half times the cores) and the staging and
   decode-chunk knobs and saves the result ([Tuning](tuning.md)). On LVIS 6 threads beat 9 or 12 (SMT adds
   nothing at 800 x 1333), on a 16-core A100 box an image pipeline ran at 11.1k / 22.2k / 25.2k images/s
   from a bake with 6 / 12 / 16 threads: the best value depends on the machine, which is why it is a runtime
   knob.
2. **Bake at the training size.** [`forebay.bake_for(pipe, out)`](bake.md) rewrites the dataset at the resolution
   the pipeline needs (short side about 1.43x the output for random crops) in the order it reads, so decode
   touches fewer pixels. `image_cls_timm` went from 11,228 images/s as-is to 17,772 baked and tuned;
   `metric_learning` 12,635 to 19,623. Check the baked size (`bake_for` prints it): the scenario holds only
   while the data you read stays in the page cache.
3. **A cheaper codec.** For lossless frames, PNG decode is the CPU cost: `format=forebay.ImageFormat.FBZC`
   decompresses on the GPU (`explain` suggests it). `store=forebay.BakeStore.OUTPUT` stores a deterministic
   pipeline's output tensors raw, read with no decode at PCIe speed, for about 2.5x the bytes of compact FBZC;
   it needs a pipeline without random crops ([Baking](bake.md#what-bake_for-chooses)).
4. **The GPU's decoders.** `jpeg=forebay.Jpeg.GPU` / `HARDWARE` ([Images](../guides/images.md#decoding-and-resizing)).
   On the benchmark GPU (no hardware JPEG engine) per-image nvJPEG was slower than the CPU decode; the engine
   of an A100 / H100 is where `HARDWARE` should pay, and it is not measured in this repository.
5. **Reuse decoded images.** With oversampling (weights above 1) a window plan with a GPU decoded pool (`forebay.tuning.Image(gpu_pool_mb=)`) keeps
   decoded images on the GPU and cuts a fresh crop and flip from them, so repeats do not decode again
   ([Shuffling](shuffle.md#window-plans), [Memory](memory.md)).

Warm the cache the way the run will have it before measuring or tuning: the sweep measures what it reads.
For the tensor lane (latents, embeddings) the limit is the page cache's copy into pinned memory: about 3.2 GB/s
per core, 19.4 GB/s at most on the benchmark box, so 12.3 GB/s (94 % of its PCIe 3 link) took 4.5 cores;
filling a PCIe 4 link that way takes about 8 cores.

## Local NVMe, larger than RAM

Now reads reach the drive, and a global shuffle makes them random: one ranged read per item, merged by the
read scheduler when two items are close, which also fetches the bytes between them. The plan view shows the
cost before any IO (`over_read` in `plan_view().summary()`, `read/use` in `tradeoffs()`). On the 256-image toy
pack a global order read 6.2 MB for 1.5 MB of images ([Shuffling and IO cost](shuffle.md#measure-it)); on a
real dataset the gap grows with its size.

- **Bake in plan order.** `forebay.bake_for` writes the rows in the order epoch 0 reads them, so a shuffled epoch
  becomes long sequential reads (256 GETs to 1 on the toy set; 0.02 to 0.04 GETs per sample on the zoo's
  object-store runs); `batch["row"]` then names baked rows ([Baking](bake.md#order)).
- **Runs and blocks for packed data.** `forebay.Runs(k)` and `forebay.Blocks(b, w)` read adjacent items together. They
  trade independence between the items of a batch, which costs nothing when storage order is random and a
  lot when it is by class or by video: check the label mix with `plan_view`.
- **IO knobs.** `io_threads`, `part_mb`, `io_limit`, `max_inflight_mb` are in [`forebay.Tuning`][forebay.Tuning];
  `forebay.tune` sweeps `lookahead`, `io_threads` and `part_mb` always. Measure with the data cold if the real run
  will be cold.
- What was measured: `asr_lhotse`, LibriSpeech with 13 GB of data against a smaller page cache, delivered
  2,613 samples/s tuned (1,030/s for Lhotse's loader), bound by FLAC decode, not by the drive. No zoo entry
  compares a cold NVMe with a warm one for images, so there is no number for the cost of cold random reads
  here: the plan view's request and byte counts are what to compare.

## Object store (S3)

Each GET has a latency and a price, so the number of requests, not bandwidth, sets the read rate. A global
shuffle of small objects is the worst case: ImageNet from S3 with 20 ms added latency (local rustfs plus
`netem`, no TLS), batch 256, delivered 2,295 to 2,387 images/s globally shuffled, 7,150 with
`forebay.Blocks(64, 16)` and 7,828 to 8,514 with `forebay.Runs(64)` (about 32x fewer GETs; the same pipeline on local
files runs at 7.4 to 9.4k). In that order:

1. **Fewer, larger reads.** `Plan(shuffle=forebay.Runs(64))` or `forebay.Blocks(b, w)` if the stored order is random
   (as `build_pack` and `bake_for` write it); a window plan if you oversample or need batch rules over
   remote data. The stored order of a dataset ingested in source order is meaningful (by class, speaker,
   video), and runs would batch near-duplicates: bake instead, which keeps the shuffle.
2. **Pack small objects.** One object per image is one GET per image whatever the shuffle: ingest into Lance
   or index WebDataset shards ([Getting data in](../guides/ingest.md)). `forebay.bake_for` writes
   `s3://` outputs.
3. **See the cost before paying it.** `pipe.tradeoffs()` lists each candidate plan's GETs per sample, estimated
   rate and `$/epoch` at S3 request prices, and the diversity you give up. S3 sustains about 5,500 GETs per
   prefix per second before throttling; `explain` warns when the rate nears it.
4. **IO knobs for the store.** `io_limit` (concurrent requests), `remote_window` / `remote_staged_mb` (tensor
   lane: size to latency x bandwidth), `part_mb`, `max_inflight_mb` (about bandwidth x round trip).
   `forebay.tune` found +3 to +23 % on the tensor lane over a 20 ms store (`remote_window`, part size, one IO
   thread). Tune against the real store: the model uses 25 ms and 64 streams for `s3://` by default.
5. **Tensors and many small values** are read item by item and are not merged by runs, blocks or baking: store
   several items per row so one GET serves several.

Measured only against a local S3-compatible store with added latency: the CPU cost of TLS and real S3's
per-prefix limits are not in the numbers. Folders of videos on S3 are indexed by downloading each object
whole the first time (`explain` says so): ingest them once ([Video](../guides/video.md)).

## One GPU

Start with the defaults, run `pipe.explain()`, and change what its first finding says. The usual path:
`forebay.tune` once per machine and pipeline shape (`pipe.to_torch(..., tuning=forebay.Tuning.load(path))`, or
`pipe.tuned(t)`), `forebay.bake_for` when the loader is decode-bound, `ceiling(step)` to see how far a faster loader
could go. A tuning is for a machine and a pipeline shape: re-run it after a bake or a GPU change.

`lookahead` (default 4, swept by `forebay.tune`) and `max_batches_out` (4) are the batches in flight. Batches your
loop keeps alive (a list of tensors) hold their buffers: [Memory](memory.md).

## Several GPUs, one process per GPU (torchrun)

Every rank builds the same `Plan` with `rank=(world_size, rank)` and reads its slice of each global batch
([Multi-GPU](../guides/multi-gpu.md)); `batch` is the global batch. Nothing is shared between the ranks'
pipelines, so the machine's cores are the shared resource. By default a data-parallel GPU pipeline takes its
share: `forebay.host.cores()` divided by the number of ranks on the node, counted as the GPUs the process sees
(up to the world size). Under `torchrun`, where every rank sees every GPU of its node, eight ranks on a
32-core, 8-GPU node take 4 decode threads each. When each rank sees only its own GPU
(`CUDA_VISIBLE_DEVICES` set per rank), forebay cannot count the ranks: give each rank its cores, by
`forebay.tuning.Loader(threads=)` or by pinning the rank's CPU affinity before building the pipeline (`forebay.host.cores()` reads
the affinity mask and the cgroup limits, so a scheduler that pins ranks, such as SLURM with
`--cpu-bind`, needs nothing more).

```python
pipe = (forebay.Pipeline(plan).image(size=224)
        .to_torch(local, tuning=forebay.Tuning(loader=forebay.tuning.Loader(threads=cores_for_this_rank))))
```

`forebay.tune` run on one rank with the real thread budget finds the per-rank value, and one saved `Tuning`
profile (it holds `loader.threads` and `loader.lookahead` too) can be loaded by every rank. Several pipelines in one
process (training and evaluation iterating at the same time) each take the process's share: give the
second one fewer `loader.threads`.

What scales with the number of GPUs, and what does not:

- Decode CPU is per GPU: the number of cores per GPU is the lever that the zoo's CPU-bound entries name
  (`metric_learning`, `image_cls_timm`, `landmarks_rwsa`: "nvJPEG on a hardware JPEG engine, more cores").
- NVDEC engines are per GPU (one on the benchmark card, five on an A100); `forebay.tuning.Video(sessions=)` per lane.
- Each rank reads only its slice, so a shared store sees the union of the reads, not `world_size` copies.
  A shuffle that is cheap on one GPU is as cheap on eight; the request rate against the store is what grows.
- A run stopped on 8 GPUs resumes on 2 from the same `state_dict`.

## One process, several GPUs

`pipe.to_torch([0, 1, 2, 3])` starts one lane per device in this process and delivers a list of per-device
batches. By default the lanes split the process's cores between them (four lanes on 32 cores: 8 threads each);
a `loader.threads` you set is per lane. Your loop is one Python thread stepping all devices, which is the usual reason to prefer
torchrun for more than a couple of GPUs; the data side is the same in both
([Multi-GPU](../guides/multi-gpu.md#one-process-several-gpus)).

## Several models or experiments per GPU

Several pipelines in one process work, and **share nothing**: each running pipeline has its own decode
threads, staging buffers, IO runtime, output pool and any decoded pool. Between pipelines only the OS page
cache (so a second pipeline over the same files reads from memory, not the drive) and the compiled-kernel
cache are shared. Two pipelines over the same data each read and decode it.

```python
--8<-- "snippets/performance_two_pipelines.py"
```

```text
VRAM held by a running pipeline: A +152 MB, B +98 MB (batch 64 at 224)
machine threads: 12
A ran 6 decode threads
B ran 6 decode threads
last step, same rows: False
```

What to set:

- **Same data for every model: one pipeline.** Decode and augment once and step each model on the batch.
  This is the cheapest case and the only one that decodes a sample once.
- **Different data per model** (another seed, another augmentation, a train and a validation pipeline): one
  pipeline each, with `threads` summing to about the cores (`cores() // n`, above). A pipeline that is not
  being iterated holds no threads or buffers: lanes start when its iteration starts and are released when
  that iteration is closed or collected ([Memory](memory.md)), so a validation pipeline costs its resources
  only while it runs. Close iterators you advance by hand (`it = iter(pipe)`; `it.close()`) before the
  process exits.
- Budget per running pipeline, not per process: host RAM and VRAM add up (the figures above are the toy run:
  VRAM scales with batch bytes x `max_batches_out` and the pinned staging, [Memory](memory.md)).
- The same plan and seed give the same batches in two pipelines; different seeds give different orders and
  draws, so two experiments differ only by what you changed.

## A machine without a GPU

`.to_numpy()` or `.to_torch("cpu")`, or no output call at all: every lane and built-in stage runs on the CPU,
no CUDA is touched ([Where batches go](../getting-started/outputs.md#without-a-gpu)). `explain()` says the
pipeline ran on the CPU, which GPU paths its lanes would take on a GPU, and reports map stage host time.

```python
--8<-- "snippets/performance_cpu.py"
```

```text
ndarray float32 (32, 3, 64, 64)
[speed] Map stages take 96% of the loop's wait
[cost] This pipeline runs on the CPU
[speed] Measure this machine's IO knobs (forebay.tune)
```

The first finding is the augmentation: on the CPU `.augment` runs in Rust over all cores on the consumer's
side, so its time is the loop's wait, and it competes with the decode threads for the same cores. The levers
are the ones for any CPU-bound pipeline: fewer and cheaper ops, a [bake](bake.md) at the training size so decode
touches fewer pixels, `threads` and `forebay.tune`, and more cores. Measured speeds of the CPU stages are in
[Augmentation on the CPU](../guides/augment.md#on-the-cpu) (for example `.augment` 256² to 224² 9,100 images/s
on 12 threads, RandAugment 9,800); there is no end-to-end CPU-only entry in the zoo, so no whole-pipeline
number. What needs a GPU (user Triton kernels, `jpeg=GPU`, NVDEC, GPU pools) raises rather than falling back.

## What is slow

Start from what you see. "GPU idle between steps" is only a loader problem if the loop waits for batches:
`explain()` reports that wait, and `forebay.trace(path)` shows `python.wait` (blocked on the loader) against
`python.step` (your step) on the timeline.

| symptom | what it usually is | what to do |
|---|---|---|
| GPU idle between steps, `explain` says `loader-bound` | the loader is the limit: read the first finding | the rows below |
| GPU idle, `explain` says `training-bound` | the loader keeps up; the idle is in your step (host syncs, small kernels) | profile the step (`forebay.trace`, Nsight); a faster loader gains nothing; `ceiling(step)` |
| CPU at 100 %, decode threads busy | decode-bound ("Image decode is CPU-bound", "Use more decode threads") | `forebay.tune` (threads); [`bake_for`](bake.md) at the training size; `jpeg=forebay.Jpeg.GPU` / `HARDWARE` on a GPU with a JPEG engine; FBZC for PNG; more cores per GPU |
| CPU at 100 %, but many pipelines or ranks on one box | threads oversubscribed: ranks that each see one GPU, or several pipelines at once, each take every core | `forebay.tuning.Loader(threads=cores() // n)`, or pin affinity per rank ([torchrun](#several-gpus-one-process-per-gpu-torchrun)) |
| CPU at 100 %, in your `.python` function | the function holds the GIL | `forebay.tuning.Python(threads=)` only helps if it releases the GIL; move work to a lane, `.map` or a kernel |
| low read throughput on object storage, GET counts high | one GET per item | `shuffle=forebay.Runs(k)` / `Blocks`, a window plan, `bake_for`, packed shards; `io_limit` |
| low read throughput, drive busy, bytes read well above bytes used | read amplification of a global shuffle | bake in plan order, runs / blocks ([`over_read` and `read/use`](#local-nvme-larger-than-ram)) |
| NVDEC at its limit (video) | the decoder engine binds (NVML's decoder % reads about 30 % at saturation on the benchmark card, so use `explain`'s session busy figure) | `decode=forebay.VideoDecode.HYBRID`, `forebay.tuning.Video(sessions=)`, `align=forebay.Align.KEYFRAME`, short GOPs, a downscaled copy, a decoded pool ([Video](../guides/video.md)) |
| padding wastes compute (audio) | batches padded to the longest clip | `.audio(buckets=...)` |
| memory grows | `lookahead`, `max_batches_out`, pools, kept batches | [Memory](memory.md) |
| first batch takes seconds | planning, lane start-up; for video folders indexing | `explain` prints the time to the first batch; ingest folders once |

### The findings

`explain()` returns [`Finding`][forebay.explain.Finding]s, most valuable first, each with the measurement behind
it (`why`), the call that applies it (`do`), and a [`FindingKind`][forebay.options.FindingKind]: `speed`
(loader throughput), `cost` (CPU, bytes or setup time, not step time), `quality` (what the pipeline delivers,
not how fast). When the loop is not waiting, findings are `cost` ones.

```python
--8<-- "snippets/performance_findings.py"
```

```text
loader_bound: True | kinds: ['speed', 'cost', 'quality']
[speed  ] gain 1.0  Measure this machine's IO knobs (forebay.tune)
           do: rep = forebay.tune(pipe); rep.tuning.save(PATH); then .to_torch(..., tuning=forebay.Tuning.load(PATH
```

The set of findings differs between runs of a toy loop (the map-stage finding appears when the stage takes a
third of the wait); on a real run they are what `explain` ranks. The messages the code can produce, with where
to go:

| finding (kind) | lane | means | fix |
|---|---|---|---|
| Measure this machine's IO knobs (forebay.tune) (speed) | all | the loop waits and the knobs are at their defaults | [`forebay.tune`](tuning.md) |
| Map stages take N% of the loop's wait (speed) | all | `.map` / `.augment` / `.text` host time on the consumer's thread | fewer, larger stages; per-sample Python out of `.map`; tokenizer processes (`forebay.tuning.Text(workers=)`); [Custom kernels](../guides/kernels.md) |
| This pipeline runs on the CPU (cost) | all | no CUDA device was asked for | [`.to_torch("cuda")`][forebay.Pipeline.to_torch] if there is a GPU |
| Use more decode threads (threads=N) (speed) | image, audio | decode threads busy while the loop waits and cores are free | `forebay.tuning.Loader(threads=N)`, `forebay.tune` |
| Image decode is CPU-bound / Audio decode is CPU-bound (cost) | image, audio | every hardware thread is busy decoding | [bake](bake.md) at the training size; `jpeg=GPU`; PCM instead of FLAC (about 10x cheaper decode, 2x the bytes); more cores |
| Store the frames as FBZC and decompress them on the GPU (speed) | image | PNG decode binds | `format=forebay.ImageFormat.FBZC` |
| Near-lossless video would store these frames ~20x smaller (cost) | image | PNG frames, storage or IO bind | measure with `python -m forebay.tools.storage_probe`, then HEVC 4:4:4 at CRF 10 and `ingest_lance` |
| N items spilled past the batch's pinned staging (speed) | image | crops larger than the staging assumed | `forebay.tuning.Image(staging_mb=)` |
| Issue fewer, larger reads (a to b GETs per sample) (speed or cost) | image, audio | requests, not bandwidth, set the rate on object storage | `shuffle=forebay.Runs(k)` / `Blocks`, [bake](bake.md); the finding lists each option's GETs |
| Bucket clips by duration (a % to b % padding) (cost) | audio | zero padding in batches | `.audio(buckets=[...])` (the finding gives the edges) |
| Decode on idle CPU cores too (decode=HYBRID) (speed) | video | NVDEC binds, CPU idle | `.video(decode=forebay.VideoDecode.HYBRID)`, `forebay.tuning.Video(cpu_decoders=N)` |
| Use more NVDEC sessions (sessions=N) (speed) | video | sessions busy but mostly not waiting on the engine | `forebay.tuning.Video(sessions=N)` |
| Start clips on keyframes (align=forebay.Align.KEYFRAME) (speed or quality) | video | lead-in decoding before each clip | `.video(align=forebay.Align.KEYFRAME)`; starts fall on the GOP grid |
| Re-encode with short GOPs (speed or quality) | video | long GOPs cap random access | bake a re-encoded copy: `forebay.bake(..., transcode={"media": forebay.Video(gop=forebay.Gop.AUTO, pipeline=pipe)})` |
| Store a downscaled copy (speed) | video | sources are much larger than the output | re-ingest or bake downscaled |
| Pre-crop the videos to the crop regions (speed) | video | whole frames decode for small crops | crop while ingesting, or frames as JPEG rows with `.image(clips=...)` |
| Turn on the decoded pool (speed) | video | several units decode the same clip | `forebay.tuning.Video(gpu_pool_mb=)` |
| Ingest the folder once into a Lance dataset (speed or cost) | video | videos indexed on the fly each run | `forebay.tools.ingest_lance` |
| N clips skipped: codec not decodable on NVDEC; N clips shorter than requested; N items skipped / replaced (quality) | video | data problems | transcode; `short=forebay.Short.SKIP`; `forebay.debug(log=True)` |
| Decompress on the GPU (or add workers); Reading binds (workers idle); The PCIe link binds (speed or cost) | patches | CPU decompression, reads, or the link binds | `decompress=forebay.Decompress.GPU`; `Window(reuse=samples)`; a smaller dtype |
| The PCIe link binds; Read more items at once; The store's throughput binds; Latency binds the reads; Tensors are small for object storage (speed or cost) | tensor | the link, concurrency, the store, or request size binds | `io_limit`; `forebay.tune` (`lookahead`, `remote_window`); store several items per row; a nearer store or a local copy |
| More threads for the per-sample function; Reads bind (speed) | `.python` | its threads are saturated, or the reader is | `forebay.tuning.Python(threads=)`; `Window` / `Runs` |

The findings are ordered by an estimated gain, capped at the ceiling when `ceiling(step)` has been measured:
trust the order, treat the magnitudes as rough ([Limits](explain.md#limits)).
