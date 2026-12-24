---
name: optimize-loader
description: Make a forebay data pipeline deliver faster, or use less CPU, memory or storage. Measures whether training waits for data (explain, ceiling, trace), then climbs a ladder of levers from exact to approximate (runtime tuning; decode placement and priming that keep pixels correct but not bit-identical; sampling changes such as primed read order, runs, blocks and windows that read fewer, larger ranges), measuring each fairly and checking each tier's data is still correct. Use when a forebay loader is slow, the GPU waits for data, a training job is input-bound, or someone asks to tune, prime or speed up a forebay pipeline.
when_to_use: There is already a forebay pipeline (for converting another loader to forebay first, use the convert-loader skill). Also for multi-GPU core budgets, object-store read costs and deciding whether priming or a block shuffle pays.
---

# Optimize a forebay loader

The job is done when the user can see the whole trade-off on their machine: how fast each tier of change makes
the loader, what each tier changes about the data, and the check that shows the data is still correct; with the
chosen settings saved where the training job loads them. A faster loader is only worth something while training
waits for it: first find out whether it does.

## 1. Is the loader the limit?

Measure with the **real training step**, not the loader alone:

```python
import forebay
pipe = make_pipeline().to_torch("cuda:0")
ceiling = pipe.ceiling(train_step, batches=4)   # a dict: the step's own limit, on cached batches
print(ceiling["samples_per_s"], ceiling["step_ms"])
for step, batch in pipe.steps():                         # a few hundred steps of real training
    train_step(batch)
    if step == 300:
        break
report = pipe.explain()                          # verdict, where the wait went, findings by estimated gain
print(report)
```

- `report.loader_bound` is `False`, or the loader is within about 10% of the ceiling: the loader is not what limits
  training. Stop, and say so with the numbers.
- `True`: the loop waited for data. Read the summary (delivered rate, decode-thread utilisation, where the wait
  went) and the findings, which are ordered by estimated gain and capped at the ceiling.

Call `ceiling` and `explain` on the **same pipeline object**: `explain()` caps its findings at the ceiling
measured on that object, and prints "ceiling: not measured" for any other.

Read the verdict against the ceiling. The summary's wait share counts asynchronous GPU work as waiting, so with a
CUDA training step it overstates the loader's share; "the loader delivers 66% of the ceiling" is the number that
decides. `explain()` on a loader-alone loop makes everything look loader-bound: use that only to compare
configurations.

## 2. The trade-off ladder

Speed comes from four tiers of change, each giving up a little more exactness for speed. Explore every tier the
user's goal allows, measure what each buys on this machine, and present the results so the user chooses with the
numbers in front of them. Do not stop at tier 0 because it is the safest, and do not cross into tier 3 on your
own.

| Tier | What stays the same | What may change | Levers | Check |
|---|---|---|---|---|
| **0. Identical** | every batch, bit for bit | nothing | `forebay.tune` (threads, look-ahead, staging, IO), `loader.prefetch` (map stages on helper threads), cores per GPU and pinning, process layout | rows step by step |
| **1. Same samples, correct pixels** | which samples, labels, targets and augmentation draws | pixels, by about a level (decoder, resize filter) | GPU or hardware JPEG decode, reduced-scale decode, resize device and filter | evaluation pixels per source row: mean about 1 level, PSNR above 40 dB; labels exact |
| **2. Same dataset and distribution** | the dataset, coverage per epoch, label distribution, augmentation distribution | the sample sequence and which samples share a batch; for priming also pixels (re-encode and resize) | priming at training resolution (stored in read order), `forebay.Runs(k)`, `forebay.Blocks(b, w)`, `forebay.StorageWindow(...)` plans, keyframe-aligned video clips | coverage per epoch, per-batch label mix, `tradeoffs()`; for priming also pixels per source row |
| **3. Different training** | nothing guaranteed | resolution, augmentation strength, which samples are used | lower resolution, fewer ops, subsampling | not a loader optimization: only on the user's explicit decision |

Ask which tiers are allowed when the request does not say. "Without changing what it trains on" usually allows
tiers 0 to 2 (the model sees the same dataset, labels and distribution); a bit-exact reproduction or a paused run
allows tier 0 only. When the user asks for maximum speed, climb to tier 2 and report every rung.
[reference/fidelity.md](reference/fidelity.md) has the check for each tier as code.

## 3. Measure fairly, every time

Use [scripts/measure.py](scripts/measure.py) (`measure(lambda: pipe, seconds=20)` returns samples/s, batches,
first-batch time and RAM added). The rules in [reference/benchmarking.md](reference/benchmarking.md) are not
optional; each one prevented a fake result:

- an idle machine (check `ps` for other heavy jobs, not only the load average), data warm in the page cache,
  repeats back to back;
- at least 10 batches and 20 seconds after a warm-up, the device synchronised, three repeats, the median;
- the same batch, output size and device on both sides of a comparison.

Record a baseline before changing anything, and keep a change only if it beats the spread between repeats.

## 4. Find the limit

Match what `explain()` and the machine show to the table in [reference/levers.md](reference/levers.md) ("What is
slow"). Useful views:

- `pipe.explain()` summary: decode threads busy %, wait share, time to first batch.
- `top` during iteration (all cores busy means CPU decode), `nvidia-smi dmon` (SM, NVDEC and PCIe use).
- `with forebay.trace("trace.json"): ...` then open it in Perfetto (`ui.perfetto.dev`): where each thread spends
  each step, and `python.wait` against `python.step` for the training loop.
- `pipe.tradeoffs()` before changing the shuffle or the storage layout: requests, bytes and estimated rate per
  candidate plan, with what each gives up.

## 5. Climb the ladder

One change at a time, re-measured, checked for its tier.

### Tier 0: identical batches

- **`forebay.tune`** sweeps the runtime knobs on this machine:
  ```python
  rep = forebay.tune(pipe.to_torch("cuda:0"))          # tune the pipeline as it will run: with its device
  print(rep)
  rep.tuning.save("tuning-gpu0.json")
  pipe = make_pipeline().to_torch("cuda:0", tuning=forebay.Tuning.load("tuning-gpu0.json"))
  ```
  Tune with the output device; tuning a device-less pipeline measures the CPU path and its choices slow the GPU
  path. It runs about 25 short trials (about 4 minutes on a desktop) with no progress output. It measures the
  loader alone, without your step, and its gains come from short trial pairs: on a shared machine a +27% "gain"
  re-measured at +0.6%. Re-measure with the step before keeping. When it keeps the defaults, that is a result:
  report the rung as "defaults confirmed".
- **Map stages on the training thread.** When `explain()` says "Map stages take N% of the loop's wait", the
  stages after the sources run on the training loop's thread. `forebay.tuning.Loader(prefetch=2)` runs them on
  helper threads, 2 batches ahead, with identical batches. GPU pipelines whose stages are all forebay's own
  (`.transform`, `.mixup`, `.mosaic`, ...) do this by default from forebay 0.1.0 (it took ImageNet-500 with
  RandAugment from 12.0k to 15.0k images/s with the step on an RTX 2060 SUPER; earlier releases ran them inline);
  a user `.map` stays inline unless you set `prefetch`, so check that the function is safe to run on another
  thread first. `forebay.tune` does not sweep `prefetch`: try 0, 2 and 4 by hand.
- **Your own stages.** A `forebay.Python(fn)` source is limited by the GIL, and `.map` by what it runs; `explain()` says
  when. Move the work to a built-in op, `.transform`, or a Triton `.kernel` (same results, by construction or by a
  check against the old stage).
- **A remote dataset: a local cache.** Over S3 or HTTP every epoch fetches the dataset again.
  `forebay.tuning.IO(cache_mb=, cache_store=)` keeps the fetched items on disk, in RAM, or in files `forebay.Tensor`
  reads straight into GPU memory (`forebay.options.CacheStore`); the plan decides what stays and fetches ahead into it, and
  the batches never change. `pipe.resources()` (before a run), `explain()` and `forebay.tune`'s report suggest a
  size and store; `tune` does not measure it, since it pays off from the second epoch. Ask before turning it on:
  it takes disk or RAM. Compare epochs after the first.
- **Memory is short.** `pipe.resources()` lists every allocation with the setting that sizes it, against what the
  machine has free, before a run: compare candidate settings with it rather than by trial and error.
- **Several GPUs per machine.** Ranks share the cores. One process per GPU, each pinned to its own cores, delivered
  the most in forebay's measurements (35.0k against 29.9k images/s on 4 A100s); state each rank's share with
  `forebay.host.limits(cores=)`, which forebay takes whole. One process driving all GPUs (`to_torch([0, 1, 2, 3])`)
  was 6 to 12% slower but saves a process's RAM per GPU.

### Tier 1: same samples, correct pixels

- **JPEG decode placement.** `jpeg=forebay.Jpeg.HARDWARE` uses a hardware JPEG engine: only when
  `forebay.capabilities()` lists `HARDWARE` for the GPU (A100, H100 and similar). On a GPU without one it cost 43%
  and peaked at 7 GB of VRAM. `forebay.Jpeg.GPU` is nvJPEG on any GPU; on small GPUs it can be slower than the
  CPU decode: measure. The default CPU path already decodes large crops at a reduced DCT scale (`dct_scaling`).
- **Resize device.** `resize_on=forebay.ResizeOn.AUTO` (the default) already resizes on the GPU; `ResizeOn.CPU` moves it
  to the decode threads, which costs throughput when they are busy (-20% on ImageNet-500). Measure it only when the
  GPU is the limit.
- **Video.** `decode=forebay.VideoDecode.HYBRID` adds CPU decoders when NVDEC is busy and cores are idle;
  `forebay.tuning.Video(sessions=)` sets NVDEC sessions (default one per engine). Both are tier 0 for which frames
  arrive and tier 1 for their pixels.

### Tier 2: same dataset and distribution, fewer and larger reads

Priming pays wherever decode is expensive. The read-pattern levers (runs, blocks, windows) pay over an object
store, a network filesystem, or data larger than RAM, where each request costs milliseconds; on a warm local page
cache they gain little, and on data indexed in place as one file per sample they gain nothing (each file is its
own read whatever the order: `tradeoffs()` shows 1.0 requests per sample for every candidate). Compare candidates
with `pipe.tradeoffs()` first.

- **Priming at training resolution.** `forebay.priming.prime_for` re-encodes the data at the size the pipeline needs and
  stores it in the order the plan reads it, which cuts decode work when the sources are much larger than the
  training resolution or expensive to decode (PNG, AVIF, long-GOP video), and turns many small reads into a few
  long ones:
  ```python
  report = forebay.priming.prime_for(pipe, "data/primed")     # measures the codec, verifies samples, writes, publishes
  print(report)                                       # sizes, chosen codecs, verification PSNR
  fast = report.pipeline                              # later runs: forebay.priming.primed_pipeline(pipe, "data/primed")
  ```
  Estimate before priming: compare the sources' median short side with the primed size (about 1.43x the output
  side for random crops, so about 320 px for 224 px crops). ImageNet's median is about 374 px, so its copy is as
  large as the source and gained +5 to +8% with the step; sources several times the training size gain far more.
  A `dry_run=True` measures codecs first and takes nearly as long as priming itself (minutes for 150k images), so
  use it for size on large datasets, not as a quick check. The copy should fit in the page cache.
  `prime_for` chooses item or block reads by measuring without your step; with the step, item reads won on
  ImageNet-500 from the local page cache (12.6k against 12.4k), and block reads won five times over from S3 (10.0k
  against 2.0k): try both with `primed_pipeline(pipe, out, reads=forebay.Reads.ITEMS)` and
  `forebay.Reads.BLOCKS`. For an object store, prime onto the store itself (`prime_for(pipe, "s3://...")`): the
  codec is then measured where it is read. Re-tune on the primed pipeline. It changes pixels (re-encode, and an area resize before
  the pipeline's own resize: about 2 levels and 37 dB for JPEG q95) and the sample sequence; check both
  (fidelity.md), matching rows with `forebay.source_rows(fast)`. Lossless FBZC (`codec=forebay.Codec.FBZC`, then
  `forebay.Image(format=forebay.ImageFormat.FBZC)`) keeps pixels exact apart from the area resize and moves decode to the
  GPU, at a larger size.
- **`Plan(shuffle=forebay.Runs(k))`** reads `k` neighbouring rows per request; **`forebay.Blocks(b, w)`** reads
  blocks of `b` rows and mixes `w` of them per batch. Batches hold neighbours, so on data stored in class or video
  order the per-batch label mix narrows: check it (fidelity.md) and prefer a primed copy, which is stored in a
  shuffled order, or a smaller `k` / `b`. A block shuffle merges reads only up to a quarter of the read arena:
  keep `b x w x` the mean item size under `read_arena_mb / 4` (256 MiB by default) or raise
  `forebay.tuning.IO(read_arena_mb=)`. Past it, `Blocks(256, 16)` on ImageNet fell from 4.9k to 2.8k/s.
- **Window plans** (`Plan(window=forebay.StorageWindow(reuse=, pool_mb=, block_mb=))`) read blocks into a resident pool
  and serve several uses from one read, for oversampled data and rules over remote data. On data stored in a
  random order they read the fewest requests of any in-place plan: `StorageWindow(reuse=1, pool_mb=256, block_mb=8)`
  ran ImageNet from S3 at 4x a global shuffle with the same batch mix. Every stored blob column sizes the
  windows; when the dataset stores large columns the pipeline never reads, name the read ones with
  `StorageWindow(columns=[...])`.
- **Sweep the read shape on a slow store.** The sizes matter and `tradeoffs()` only ranks them (its rates ran 1.1
  to 2 times high over S3). Shortlist 3 or 4 candidates with it, then measure each with the training step, in
  interleaved rounds (benchmarking.md), next to its requests per sample (`pipe.stats()["io"]`) and its batch mix
  (fidelity.md): window plans with `block_mb` 2, 8 and 32; `Runs(64)`; `Blocks(64, 16)`; a primed copy read in
  blocks. `bench/io/read_shapes.py` in the forebay repository runs this whole sweep; on ImageNet over S3 with 20 ms
  it measured global 2.0k, runs 4.3 to 4.7k, `Blocks(64, 16)` 4.9k, windows 7.6 to 8.6k, and a primed copy read
  in blocks 10.0k samples/s (any `group_rows` from 16 to 256).
- **Video clips aligned to keyframes** (`Plan(units=forebay.Clips(..., align=forebay.Align.KEYFRAME))`) skip decoding up to a
  keyframe; clip starts move by up to one GOP (prime with a short GOP to make that small).

### When the ladder runs out

A loader that is CPU-decode bound with every allowed tier tried is at this machine's limit. Say so, with the
ladder's numbers, and list what is left: more CPU cores per GPU, a GPU with a hardware JPEG engine, or a tier the
user has not allowed yet, with its measured gain. Do not keep a change that only won inside the noise.

[reference/levers.md](reference/levers.md) has the per-setup detail (RAM-resident data, local NVMe, S3, one GPU,
several GPUs, several pipelines, no GPU) and every `explain()` finding with its fix.

## 6. Leave it runnable

The training job must get the chosen settings: the saved `Tuning` file in its `to_torch(..., tuning=)`, the primed
dataset with `primed_pipeline`, the shuffle in its `Plan`. Put them in the training code, behind a clear switch
when they belong to a tier the user has not chosen yet.

## 7. Report: the ladder

A table, one row per rung tried: tier, change, samples/s with the training step (median and spread), against
the ceiling, RAM added, first batch, what it changes about the data, and the check's result. Then the machine,
load and data state; whether training was loader-bound before and after; which rungs you kept, which you
reverted and why; and the files written (tuning JSON, primed dataset, code changes). End with the user's choice:
the fastest setting within each tier, so they can pick how far to go.
