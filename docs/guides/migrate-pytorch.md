# Coming from torch DataLoader

**Start with the time your training loop spends waiting for data.** On the [image workload below](#throughput-and-the-trainers-wait),
forebay delivered 12 times as many images per second as the fastest standalone torch loader. Training ResNet-18
was 12% faster than with the best torch configuration for training. On MNIST, tuning the torch worker count
saved enough time that converting the dataset would have cost more than it saved over 14 epochs.

- [Port a torch recipe](#what-corresponds-to-what), [check the order it delivers](plan-quality.md), [fine-tune a language model](#language-models-and-fine-tuning) or [use a coding agent](agents.md).
- [Choose a first step](#where-to-start-and-when-to-stop) or [estimate when conversion pays off](#does-a-conversion-pay-for-itself).
- [Compare throughput and memory](#worker-processes-against-forebay-measured), [random draws](#do-the-batches-depend-on-the-worker-count) and [mid-epoch resume](#resume-in-the-middle-of-an-epoch).

## What corresponds to what

| torch | forebay |
|---|---|
| `Dataset` with `__getitem__` over files | [`forebay.index.files`][forebay.index.files] / [`forebay.index.table`][forebay.index.table] (a manifest, nothing copied); per-sample Python: [`forebay.Python`][forebay.Python]; a `Dataset` that cannot be indexed in place: convert it once with [`forebay.ingest.from_loader`][forebay.ingest.from_loader] ([Bring your own loader](custom-loaders.md#convert-an-existing-loader)) |
| `ImageFolder(root)`, classes from folder names | `forebay.index.files(ds, "root/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER)` (the same classes and codes); other layouts, such as class / session / frame: [`forebay.index.Template`](ingest.md#fields-from-paths) |
| `len(ds)`, `ds.classes`, `ds[i]` | `len(ds)` and `ds.classes` on a [`forebay.Dataset`][forebay.Dataset]; `ds[i]` is the row's record (source, label, attributes), not decoded data |
| `sampler`, `shuffle=`, `DistributedSampler`, `set_epoch` | [`Plan(shuffle=, rank=, seed=)`][forebay.Plan] |
| `WeightedRandomSampler`, class re-sampling | `Plan(weights=forebay.Balance(...) / forebay.RepeatFactor(...) / forebay.Weight(...), where=)` ([Sampling](../concepts/sampling.md)) |
| a `DataLoader` handed to a trainer (`len`, `set_epoch`, iterated once per epoch) | [`forebay.Epochs(pipe)`][forebay.Epochs], with the epoch and position as checkpoint state ([Training frameworks](trainers.md)) |
| `batch_size`, `collate_fn` | `Plan(global_batch_size=)` (global); the batch is a dict; [`.map`][forebay.Pipeline.map] |
| `num_workers`, `prefetch_factor`, `pin_memory`, `persistent_workers` | native threads: [`forebay.tuning.Loader(threads=, lookahead=, max_batches_out=, prefetch=)`][forebay.tuning.Loader] in a [`forebay.Tuning`][forebay.Tuning] |
| `transforms` (torchvision v2, timm, albumentations) | [`.transform`][forebay.Pipeline.transform], one chain in the same order ([table below](#transforms)) |
| mid-epoch resume | `pipe.state_dict()` / `load_state_dict()` |

## The same recipe twice

The recipe is torchvision's: an `ImageFolder`, `RandomResizedCrop`, a flip, `ColorJitter` and
`Normalize`. The toy data is the `data/images/<class>/NNN.jpg` folder of
[your first pipeline](../getting-started/first-pipeline.md), with 4 classes of 64 images. Here is the torch
version first, with every `DataLoader` knob that a training script usually sets:

```python
--8<-- "snippets/migrate_pytorch_torch.py"
```

```text
256 samples, 4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.06 std 1.18 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.25 std 1.22 labels [64, 64, 64, 64]
```

Here is the forebay version. `data/ds` is the same folder, indexed in place by
`forebay.index.files("data/ds", "data/images/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER)`. This labels samples by their directory
names, as `ImageFolder` does:

```python
--8<-- "snippets/migrate_pytorch_forebay.py"
```

```text
4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.17 std 1.11 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.05 std 1.13 labels [64, 64, 64, 64]
batch keys: ['crop', 'draw', 'epoch', 'failures', 'flip', 'image', 'label', 'position', 'row']
```

What corresponds to what:

- `.transform` takes the same transforms in the same order. `RandomResizedCrop(64)` and `HFlip()` open the
  chain, so they run in the decoder, which decodes only the crop's region. `ColorJitter` and `Normalize` are
  one fused pass on the batch ([Transforms](augment.md)). `ToTensor` is implicit, because the result is
  `float32` in `[0, 1]` before `Normalize`.
- The statistics match, but the draws do not. The means and standard deviations are of random
  augmentations, so they are close rather than equal. torch seeds every worker's RNG separately, while
  forebay draws each sample's crop and jitter from the seed and the sample's position in the stream. A seed
  gives the same augmented batches in every run, on any machine and thread count, but not the batches torch
  would give for that seed.
- There is no epoch loop. `plan.steps(e)` is the number of steps in epoch `e`, and `pipe.epoch(e)` iterates one
  epoch's steps. The plan's `last=` setting replaces `drop_last` ([below](#samplers-shuffling-epochs)).
- A batch is a `dict`, not a tuple. It holds `batch["image"]` and `batch["label"]`, both already on the
  device and ready on your current CUDA stream. It also holds `row`, the dataset row of each sample, which
  is the key back to your own data, as well as `position` and the failure counters
  ([What a batch contains](../concepts/model.md#what-a-batch-contains)). A loop written
  `for images, labels in loader` becomes `for step, batch in pipe.epoch(e)` with
  `images, labels = batch["image"], batch["label"]` as its first line.
- There is no `.cuda(non_blocking=True)`, because the batch is made on the GPU. `pin_memory` has no
  counterpart because there is no host batch to pin; the sources stage into their own pinned buffers.

## What can the loader know before this step?

A seeded sampler can tell you that the next batch needs indices 52, 47, 44 and 43. Can indices 43 and 44
share one read? With a typical map-style torch `Dataset`, the file lookup happens inside `__getitem__(i)`.
The `DataLoader` can prefetch batches, but the indices alone tell it nothing about adjacent bytes.

A dataset that implements `__getitems__(indices)` can combine reads within a batch. If you already have a
bulk reader, include it in your baseline. forebay puts the file lookup in a [manifest](../concepts/manifest.md)
and the order in a [plan](../concepts/model.md). This lets the scheduler see byte ranges across upcoming
batches before calling any decoder.

The example builds a tiny packed dataset and asks the planner about step 0 under two shuffle policies.
It then repeats the comparison with one file per image. The trace reads metadata only. The times are
estimates for one request stream at 25 ms per request and 1 GB/s.

```python
--8<-- "snippets/migrate_trace.py"
```

```text
forebay.Shuffle.GLOBAL: rows [52, 47, 44, 43], 4 reads -> 3 GETs, 423 KB fetched for 423 KB, bytes in hand after 75 ms
  part-00000.arrow [4,886,641, 4,987,508)
  part-00000.arrow [4,987,508, 5,133,210)
  part-00000.arrow [5,266,429, 5,390,512)
  part-00000.arrow [5,884,698, 5,937,242)
forebay.Runs(4): rows [58, 56, 57, 59], 4 reads -> 1 GETs, 386 KB fetched for 386 KB, bytes in hand after 25 ms
  part-00000.arrow [6,328,774, 6,398,407)
  part-00000.arrow [6,398,407, 6,505,988)
  part-00000.arrow [6,505,988, 6,659,736)
  part-00000.arrow [6,659,736, 6,714,686)
forebay.Shuffle.GLOBAL: rows [243, 133, 160, 91], 4 reads -> 4 GETs, 25 KB fetched for 25 KB, bytes in hand after 100 ms
forebay.Runs(4): rows [210, 208, 209, 211], 4 reads -> 4 GETs, 23 KB fetched for 23 KB, bytes in hand after 100 ms
```

- **What the manifest adds.** Step 0's rows map to byte ranges before anything is read. Under the global shuffle
  of the packed file, rows 43 and 44 are neighbours, so their two ranges go out as one request: 3 requests for 4
  samples.
- **What the shuffle changes.** With [`forebay.Runs(4)`][forebay.Runs] over the same file, the step's four rows
  are adjacent, and one request reads them all. The [estimate][forebay.plan_view.PlanView.estimate] falls from 75 ms to 25 ms.
- **What stays expensive.** The toy images indexed in place are one file each, so every order costs one request
  per sample. Scattered rows of a packed file are separate requests too. Planning issues those requests early,
  while earlier steps train, but it does not remove them. [Priming](../concepts/priming.md) can place samples read together in the same file.
- **What planning does not explain.** A different decoder, a smaller stored image or another shuffle changes
  throughput by itself. When you compare two loaders, change one of these at a time, and credit each speed-up to
  the change that caused it.

## Where to start, and when to stop

Each row is a starting point, the smallest change that tests forebay on it, and the evidence that decides the next
step. Stop when the model stays fed: a faster loader does not make a GPU-bound step faster.

| Starting point | Smallest useful change | Evidence for the next decision |
|---|---|---|
| Files, shards or a table you already have | Index them in place with [`forebay.index.files`][forebay.index.files], [`forebay.index.table`][forebay.index.table] or [`forebay.index.shards`][forebay.index.shards], keeping stable source IDs. Keep custom per-sample logic in a [`forebay.Python`][forebay.Python] source and batch post-processing in [`.map`][forebay.Pipeline.map]. | Compare IDs, labels, shapes, the last batch of an epoch and a resume with the current loader. Run [`explain()`](../concepts/explain.md) during real training. Stop if the model already stays fed. |
| A trusted `Dataset` that builds deterministic samples | Convert it once with [`forebay.ingest.from_loader`][forebay.ingest.from_loader] ([Bring your own loader](custom-loaders.md#convert-an-existing-loader)). Move random augmentation out of `__getitem__` first. Budget disk for the written copy. | Compare samples by source ID. The randomness check reads only the first samples twice, so test later records as well. Do not write shuffled batches, and do not freeze a random crop into the data. |
| Expensive Python work per sample | Replace one measured bottleneck at a time with a native stage. Keep the other stages and the trainer fixed. | Compare CPU time, samples per second through the model, and the wait `explain()` reports. Deterministic outputs must be equal; random ones must match in distribution within stated tolerances. |
| Many small reads, or the same media decoded every epoch | Inspect the plan with [`plan.view`](plan-view.md), estimate the storage, then try [priming](../concepts/priming.md) on a representative subset. | Check the mapping back to source rows and the fidelity of the primed copy. Report changes to order or augmentation separately. Retune only after measuring the layout change by itself. |
| Samples chosen by the model within an epoch (online hard example mining, curriculum by loss) | Keep the current loader for that workload. | Revisit when the choice can be made between epochs ([Sampling steered by training](../concepts/sampling.md#sampling-steered-by-training)). |

### Does a conversion pay for itself?

Divide extra preparation time by time saved per training pass. Measure both passes with the model running.
If the time saved is zero or negative, conversion has no payback.

For [MNIST](../examples/mnist_from_loader.md), `from_loader` wrote 60,000 images in 4.32 s (52 MB).
At the [measured training rates](#throughput-and-the-trainers-wait) on a Ryzen 5 3600 with an RTX 2060 SUPER,
forebay takes about 2.53 s per 60,000 samples. The estimates use unrounded steady-state rates and exclude
startup.

| torch loader | time per pass | saved per pass | passes to break even |
|---|---|---|---|
| 0 workers | 8.32 s | 5.78 s | 0.75 |
| 1 worker (the example's setting) | 7.43 s | 4.90 s | 0.88 |
| 2 workers | 4.04 s | 1.51 s | 2.87 |
| 4 workers | 2.77 s | 0.24 s | 18.4 |
| 6 workers | 2.77 s | 0.23 s | 18.4 |
| 8 workers | 2.80 s | 0.27 s | 16.2 |

**Tune the existing loader first.** With one worker, the conversion pays back within the first pass.
With four workers, the reference takes 2.77 s per pass. The small remaining saving would take about
18 passes to cover the conversion, more than the example's 14 epochs.

The image workload needs only an in-place index. Building it took 1.3 s. At steady state, forebay
saved about 1.4 s per 14,848 images against the fastest torch training run.

### Language models and fine-tuning

Text training has its own route. [Supervised fine-tuning](language-models.md#supervised-fine-tuning) tokenizes
prompt and response records once with [`forebay.ingest.tokenize`][forebay.ingest.tokenize] and packs them with
[`DocumentPacking`][forebay.DocumentPacking]. The [TRL comparison](../examples/sft_trl.md) runs the loader of
TRL's `SFTTrainer` next to it. Its 3.9x is packed samples delivered per second, and the two loaders differ in
padding, packing and how they tokenize the prompt boundary. Check a conversion before trusting the speed:

- Keep the reference collator as the oracle. Include a record whose prompt boundary changes the tokenization, a
  truncated answer and a partial last batch.
- Compare the retained IDs, the shifted labels, the loss masks, document isolation in packed rows, the first loss
  and the first batch after a resume.
- Report supervised targets per second through the model, with the preparation time and the storage, rather than
  samples per second from the loader alone.
- Change one thing at a time: tokenize once and build the masks, then plan windows, then change packing or
  locality. Priming is a tool for media; a text pipeline needs its own reason for it.

## Worker processes against forebay, measured

The comparison changes the whole input pipeline, including the decoder and where augmentation runs.
Use the worker sweep to see what tuning alone buys on each workload. The gap between loaders includes
all these changes.

**Setup.** One machine: a Ryzen 5 3600 (6 cores, 12 threads), 32 GB of RAM, an RTX 2060 SUPER (8 GB) and a Crucial
MX500 SATA SSD, with the data in the page cache. Two zoo workloads, each the zoo's reference loader next to its
forebay version:

| | `image` | `mnist` |
|---|---|---|
| data | ImageNet-500/100's train folder: 14,959 JPEGs, at most 500 px on the longer side | MNIST's 60,000 training images |
| torch loader | [image_cls_timm](../examples/image_cls_timm.md)'s timm transform in an `ImageFolder`: bicubic `RandomResizedCrop(224)`, flip, RandAugment m9, `Normalize` and `RandomErasing(0.25)`, in batches of 256 float32 images (154 MB) | [mnist_from_loader](../examples/mnist_from_loader.md)'s PyTorch example: torchvision's `MNIST` with `ToTensor` and `Normalize`, in batches of 64 |
| `DataLoader` settings | shuffled, `pin_memory=True`, `drop_last=True`; with workers, `persistent_workers=True` and `prefetch_factor=4`, as the zoo's benchmark sets them | shuffled, `pin_memory=True`; with workers, `persistent_workers=True` and `prefetch_factor=2` |
| forebay | the zoo pipeline without Mixup, on the folder indexed in place | the zoo pipeline, on the dataset `from_loader` wrote |
| training step | ResNet-18, channels-last, fp16 autocast, SGD: 1,320 samples/s on a batch already on the GPU | the example's network with Adadelta: 28,829 samples/s on a batch already on the GPU |

**Epoch boundaries.** These runs used forebay's default `Last.WRAP`, which fills the last batch from the
next epoch. The torch image loader drops 111 images per epoch. The torch MNIST loader ends with 32 images.
The rates below measure samples per second over continuous iteration. For matching epoch coverage in a
new comparison, set `last=forebay.Last.DROP` on the image plan and `last=forebay.Last.PARTIAL` on the MNIST
plan. Check the [last batch](#samplers-shuffling-epochs) before comparing losses.

**Method.** Each timed configuration ran three times in fresh processes. Tables show medians and, in
parentheses, the range across runs. After 10 warm-up batches or 10 seconds, each run timed at least
20 seconds and 10 batches. Memory sampling covered at least one epoch. The runs used Python 3.12.16,
torch 2.14.1+cu130 and the `fork` start method on Linux. Processes could use all 12 logical CPUs under
a 14 GiB cgroup memory limit, with `RLIMIT_MEMLOCK` at 8 MiB.

**Reading the tables.** “Alone” and “first batch” come from the loader-only runs. First batch includes
loader construction. The remaining columns come from training with a loss readout every step.
“Trainer waits” is the fraction of wall time the host spends in `next()`. It includes submitting
nonblocking GPU copies. Transfers can finish after the call returns, so this percentage cannot tell
you how long the GPU was idle. The p99 column measures the same host wait per batch.

To reproduce, use the dataset paths in `bench/migrate/workers.py` and run
`python bench/migrate/workers.py sweep image`, then `python bench/migrate/workers.py report image`.
Repeat with `mnist`.

### Throughput and the trainer's wait

`image`, in samples per second. "Alone" is the loader with no training; "with ResNet-18" is the training loop:

| loader | alone | first batch | with ResNet-18 | trainer waits | host wait (p99) |
|---|---|---|---|---|---|
| torch, 0 workers | 280 (279 to 296) | 2.3 s | 226 (223 to 227) | 81% of the time | 964 ms |
| torch, 1 worker | 268 (267 to 272) | 2.5 s | 266 (265 to 276) | 78% | 810 ms |
| torch, 2 workers | 526 (516 to 530) | 2.7 s | 523 (520 to 524) | 57% | 663 ms |
| torch, 4 workers | 943 (928 to 946) | 3.0 s | 1,016 (995 to 1,023) | 16% | 508 ms |
| torch, 6 workers | 1,258 (1,248 to 1,276) | 3.5 s | 1,116 (1,113 to 1,128) | 6% | 174 ms |
| torch, 8 workers | 1,363 (1,353 to 1,374) | 4.5 s | 1,087 (1,072 to 1,104) | 9% | 302 ms |
| forebay, 1 thread | 2,215 (2,213 to 2,218) | 0.6 s | | | |
| forebay, 2 threads | 4,326 (4,325 to 4,372) | 0.6 s | | | |
| forebay, 4 threads | 8,417 (8,348 to 8,474) | 0.5 s | | | |
| forebay, 6 threads | 12,026 (11,907 to 12,156) | 0.5 s | | | |
| forebay, 8 threads | 13,928 (13,880 to 14,097) | 0.6 s | | | |
| forebay, default (12 threads) | 16,664 (16,648 to 16,751) | 0.5 s | 1,252 (1,251 to 1,254) | 0% | 2.6 ms |

- Alone, forebay is 12 times faster than the best worker count. Most of that is not planning: forebay decodes JPEG
  on native threads at a reduced scale for the crop, and runs RandAugment, `Normalize` and erasing on the GPU, while
  the reference runs PIL and torchvision per sample in Python.
- With the training step, the gap is 12%: 1,252 against 1,116 samples per second, and the step alone runs 1,320. On
  this GPU, ResNet-18 sets the pace once the reference has 6 workers. A heavier model may narrow the gap.
- Workers beyond the cores stop helping the training loop: 8 workers deliver more alone but train slower than 6,
  on this six-core machine.
- Workers hand over batches in bursts. At 6 workers alone the median wait is 0.2 ms, but one wait in twenty is
  over a second, while a worker finishes a whole batch. forebay's waits stay near its average, because its threads
  share every batch.

`mnist`, where each sample is a 28 x 28 image and the work per sample is small:

| loader | alone | first batch | with the network | trainer waits | host wait (p99) |
|---|---|---|---|---|---|
| torch, 0 workers | 9,778 (9,672 to 9,812) | 0.9 s | 7,214 (7,181 to 7,232) | 72% of the time | 6.9 ms |
| torch, 1 worker | 8,313 (8,212 to 8,385) | 1.0 s | 8,071 (7,987 to 8,087) | 64% | 25.4 ms |
| torch, 2 workers | 16,205 (15,545 to 16,311) | 1.0 s | 14,840 (14,812 to 14,879) | 37% | 15.6 ms |
| torch, 4 workers | 28,009 (27,605 to 28,296) | 1.0 s | 21,662 (21,658 to 21,680) | 7% | 0.7 ms |
| torch, 6 workers | 34,801 (34,762 to 34,864) | 1.0 s | 21,670 (21,292 to 21,785) | 7% | 0.4 ms |
| torch, 8 workers | 40,524 (40,336 to 40,648) | 1.1 s | 21,417 (21,050 to 21,518) | 8% | 0.4 ms |
| forebay, 1 thread | 124,410 (123,831 to 125,686) | 0.25 s | | | |
| forebay, default (12 threads) | 175,344 (174,900 to 176,463) | 0.25 s | 23,676 (23,621 to 23,918) | 14% | 0.5 ms |

From 4 workers on, the reference feeds this network at 90 to 92% of forebay's rate: 21,670 at best against 23,676
samples per second, with the step alone at 28,829. At this batch size the hand-over of each batch is what the loop waits for:
forebay's `next()` takes about 0.4 ms, 14% of its 2.7 ms step, and the reference's about 0.25 ms at 4 workers.

### Memory

`image`, during the training runs. PSS (proportional set size) counts a page shared by several processes once,
split between them, so it is the memory the process tree adds to the machine:

| loader | peak PSS of the process tree | of which pinned host memory | shared memory, rise | GPU memory |
|---|---|---|---|---|
| torch, 0 workers | 2.3 GB | 0.5 GB | 0.5 GB | 4.3 GB |
| torch, 2 workers | 3.0 GB | 1.0 GB | 1.3 GB | 4.3 GB |
| torch, 4 workers | 5.6 GB | 3.3 GB | 3.7 GB | 4.3 GB |
| torch, 6 workers | 7.9 GB | 5.4 GB | 5.7 GB | 4.3 GB |
| torch, 8 workers | 10.0 GB | 7.4 GB | 7.7 GB | 4.3 GB |
| forebay, default | 2.2 GB | 0.2 GB | 0.4 GB | 5.3 GB |

The categories overlap and do not add up. CUDA allocates pinned host memory as shared memory, so the rise in the
machine's shared memory (`Shmem` in `/proc/meminfo`) counts the pinned buffers as well as the workers' batches. The
pinned figure is the peak that torch's caching host allocator held, or what
[`resources()`][forebay.Pipeline.resources] reports for forebay.

- **The batches in flight set the cost.** Each worker keeps `prefetch_factor` batches ahead: 32 batches of 154 MB
  at 8 workers. A worker builds each batch in shared memory, and the pinning thread copies it again into pinned
  memory, which torch's allocator rounds up to 256 MB blocks and keeps. Halving `prefetch_factor` halves this part.
- **Copy-on-write did not grow the workers here.** Each worker held about 100 to 180 MB of private pages at the first
  batch and fewer at the end of an epoch: the forked dataset object, a list of 14,959 paths, was not copied page by
  page. A dataset that holds large Python objects can behave differently; measure it before attributing growth to
  copy-on-write.
- **forebay uses more GPU memory.** It decodes and augments on the GPU, which costs 1.0 GB more than the reference
  in this run. Its host memory is a fixed set of buffers that does not grow with the thread count: 1.3 GB of PSS
  at 1 thread and at 12.

On `mnist` memory does not separate the loaders. The reference's process tree peaked at 1.29 to 1.38 GB in
training from 0 to 8 workers, each worker holding 13 to 68 MB of private pages, and forebay's at 1.44 GB, of which
96 MB are its fixed pinned staging buffers.

### Do the batches depend on the worker count?

The first three batches of `image` were compared across worker counts, sample by sample:

| loader | sample order | augmented pixels |
|---|---|---|
| torch, 0 workers against 1, 2, 4 and 8 | the same | 0 of 768 samples equal |
| torch, 4 workers, two runs | the same | 768 of 768 equal |
| torch with draws keyed by sample, 0 workers against 2 and 8 | the same | 768 of 768 equal |
| forebay, 1 thread against 2, 8 and 12 | the same | 768 of 768 equal |

In this test the sampler runs in the main process and the order stays fixed. torch seeds
each worker from a base seed and the worker's id, so the same sample gets a different crop and RandAugment ops at
another worker count, while a fixed worker count repeats. The reference becomes independent of the worker count when
`__getitem__` seeds Python's, NumPy's and torch's generators from the seed and the sample's index before it
transforms (the "keyed" row). That key repeats the same augmentation every time the index appears. To vary
augmentations reproducibly, include the epoch and occurrence in the key. forebay keys draws by each
use of a sample by default ([Randomness](../concepts/randomness.md)).

### Resume in the middle of an epoch

Each loader stopped after 20 full image batches. A fresh loader then produced four batches for comparison
with its own uninterrupted run. The test ran three times. Save time covers `state_dict()` alone.
Resume time includes constructing the loader and hashing the first batch's pixels on the CPU.

| loader | checkpoint | saving it | to first batch verified | next 4 batches |
|---|---|---|---|---|
| torch `DataLoader`, 6 workers: start the epoch again with the same seed and skip 20 batches | none | | 5.0 s | the same samples and pixels |
| torchdata `StatefulDataLoader`, 0 workers | 6,953 bytes | 0.2 ms | 1.0 s | the same samples, other pixels |
| torchdata `StatefulDataLoader`, 6 workers | 7,337 bytes | 0.02 ms | 1.7 s | the same samples, other pixels |
| forebay `state_dict()` | 1,837 bytes | 0.01 ms | 0.7 s | the same samples and pixels |

- Restarting with the same seed and worker configuration reproduced the pixels here. Replaying the first
  20 batches also repeated their decoding and augmentation.
- `StatefulDataLoader` restored sample order. This dataset did not checkpoint the random generators used
  for augmentation, so the pixels changed. The [keyed example](#do-the-batches-depend-on-the-worker-count)
  shows how to make the draws independent of worker state.
- forebay restored the step and position. The plan and draw keys reproduced the samples and pixels.

### Where the DataLoader is enough

- **Short training runs.** With 4 to 8 workers, the MNIST reference trained at 90–92% of forebay's
  rate. [Conversion would take 16 to 18 passes to pay back](#does-a-conversion-pay-for-itself).
  The example trains for 14 epochs.
- **Host memory on small samples.** The MNIST reference used 1.29 to 1.38 GB of host memory against
  forebay's 1.44 GB.
- **Resume without random augmentation.** MNIST's transforms draw nothing. `StatefulDataLoader` reproduced
  the next four batches and reached the first verified batch in 0.04 s with zero workers, against 0.10 s
  for forebay.
- **Online sampling.** If the model chooses the next examples during an epoch, keep the current loader.
  A forebay plan needs those choices ahead of time.

### Why forebay does not run a Dataset each epoch

A generic worker adapter would keep the decisions that matter for scheduling inside user code.
In the image comparison, three choices explain why forebay takes a different route.

- **Expose the reads.** Index files once so the scheduler can see adjacent byte ranges and plan ahead.
  When each sample lives in a separate file, [changing the layout](../concepts/priming.md) can reduce
  the request count.
- **Choose where the batch becomes float32.** The image reference collates float32 tensors in shared
  memory and copies them into pinned memory. forebay transfers 8-bit crops and forms the float batch
  on the GPU. At the fastest training settings the process trees used 7.9 GB and 2.2 GB of host memory
  respectively. Forebay used more [GPU memory](#memory).
- **Make draws reproducible across workers.** The reference reproduced pixels after replay with the same
  workers. A sample key also lets it reproduce them across worker counts. forebay supplies a draw key
  for each sample use, including for [custom Python stages](#dataset-and-__getitem__).

Keep the parts of the existing loader you trust. [Convert deterministic samples once](custom-loaders.md#convert-an-existing-loader)
or index the original files in place. Run custom work in a `forebay.Python` source or `.map`, then
[replace one measured bottleneck at a time](#where-to-start-and-when-to-stop).

## DataLoader arguments

| `DataLoader(...)` | forebay | notes |
|---|---|---|
| `dataset` | `Plan(dataset)` | a [`Dataset`][forebay.Dataset] (manifest, Lance, S3) or [`Pack`][forebay.Pack] |
| `batch_size` | `Plan(global_batch_size=)` | **global**: with `DistributedSampler` torch's `batch_size` is per rank, forebay's `batch` is the sum over ranks (`batch = per_gpu * world_size`; it must divide) |
| `shuffle=True` | `Plan(shuffle=forebay.Shuffle.GLOBAL)` (default) | `shuffle=False` is `forebay.Shuffle.NONE`; the others trade randomness for fewer reads ([Shuffling and IO cost](../concepts/shuffle.md)) |
| `sampler`, `batch_sampler` | `Plan(where=, weights=, rule=, window=, units=, epoch_size=)` | declarative, not a Python object: see [Sampling and balance](../concepts/sampling.md) |
| `num_workers` | `forebay.tuning.Loader(threads=)` | threads in your process, default one per core of this process's CPU affinity / cgroup limit |
| `prefetch_factor` | `forebay.tuning.Loader(lookahead=, max_batches_out=)` | `lookahead`: batches planned and read ahead; `max_batches_out`: finished batches held |
| `pin_memory` | (always, internally) | |
| `persistent_workers` | (nothing to persist) | sources start when iteration starts; see [epochs](#samplers-shuffling-epochs) |
| `collate_fn` | the sources' batch layout; `.map`; `forebay.Python(collate=)` | [Batches and collate](#batches-and-collate) |
| `drop_last` | `Plan(last=)` | `forebay.Last.DROP` is `drop_last=True`, `forebay.Last.PARTIAL` is `drop_last=False`; the default `forebay.Last.WRAP` fills the last batch from the next epoch ([Samplers, shuffling, epochs](#samplers-shuffling-epochs)) |
| `generator`, `worker_init_fn`, `multiprocessing_context` | `Plan(seed=)` | no processes; no worker state to seed |
| `timeout` | none | |

## Dataset and `__getitem__`

A map-style `Dataset` is a Python object that knows how to build sample `i`. forebay has no such object.
A dataset is a *manifest* that records where each sample's bytes are (file, offset and length) and holds its
scalar columns, such as labels, sizes, captions and attributes. The pipeline's sources read and decode those bytes. What
replaces `__getitem__` depends on what it did:

| `__getitem__` does | in forebay |
|---|---|
| opens a file, decodes an image, crops, resizes | `forebay.index.files` once, then a `forebay.Image()` source (it decodes, on native threads) |
| reads a label or metadata from a CSV / a list | `forebay.index.table(ds, rows, file_columns=...)`: columns of the manifest, usable in `where=`, weights, `forebay.Fields(...)` ([Getting data in](ingest.md)) |
| reads several files per sample (a pair, a camera rig) | one `forebay.index.table` row with several `forebay.index.File()` columns; one source per column |
| builds samples in ways no index describes (generated, joined from several sources, decoded by a library) | [`forebay.ingest.from_loader`][forebay.ingest.from_loader] writes every sample once into a forebay dataset, after checking that the samples are deterministic ([Bring your own loader](custom-loaders.md#convert-an-existing-loader)) |
| reads video clips, audio, tensors, 3D patches | the plan's units and the matching source ([Video](video.md), [Audio](audio.md), `forebay.Tensor`, `forebay.Boxes`) |
| calls a library on bytes or anything else | [`forebay.Python(fn)`][forebay.Python]: `fn(sample)` per sample on forebay's threads |

`forebay.Python` keeps your function and moves everything around it into forebay. forebay plans the step,
including the shuffle, ranks, weights and resume. It reads each row's bytes ahead with ranged, coalesced IO,
hands `fn` a dict with the bytes as zero-copy views, and collates the results. Here is a torch `Dataset`
over the toy files, and the same function as a `forebay.Python` source:

```python
--8<-- "snippets/migrate_pytorch_dataset.py"
```

```text
torch  : {'img': ((32, 32, 32, 3), 'torch.uint8'), 'label': ((32,), 'torch.int64')}
forebay: {'img': ((32, 32, 32, 3), 'torch.uint8', 'cuda'), 'label': ((32,), 'torch.int64', 'cuda')}
```

Differences to know:

- The function receives bytes that you did not open. `sample["image"]` is a read-only view of forebay's
  read buffer, and `bytes(x)` keeps a copy. `sample["draw"]` is the sample's draw key, and it is
  the same for any thread count, rank layout or resume. Draw from it with `forebay.random.uniform(draw, op, k)`
  during the call instead of the global RNG; there is no `worker_init_fn`.
- The function runs in threads, not processes, so pure-Python work serialises on the GIL. Libraries that
  release the GIL, such as PIL decoding, OpenCV and NumPy, scale with the thread count set in
  `forebay.tuning.Python`. `explain()` says when the function's threads are the limit. The built-in sources
  have no such limit, and that is where the speed-ups in the [zoo](../examples/index.md) come from. `forebay.Python`
  is the escape hatch, not the fast path ([Custom kernels and .map](kernels.md#which-to-use)).
- The returned batch stays on the host unless you give a device.
- Dataset columns named with a `forebay.Fields(...)` source are keys of the sample dict. The collated batch holds
  them as arrays, with categories as `int64` and numbers in the dtype they were written with, as the built-in
  sources deliver them.

Some existing `Dataset` classes cannot be turned into a manifest, such as one over a database cursor or an
in-memory structure. To keep using one, index its sample ids as a table, and look each sample up inside
`forebay.Python(fn)` by `sample["row"]`. The plan, ranks and resume then work on the ids.

## Samplers, shuffling, epochs

A torch sampler is an iterator of indices, advanced by `set_epoch` and sliced by `DistributedSampler`. A
forebay plan is a pure function: the items of step `s` depend only on the plan's arguments and on `s`. The
correspondence is:

| torch | forebay |
|---|---|
| `shuffle=True`, a new order per epoch via `sampler.set_epoch(e)` | the default; every epoch is another permutation, a function of `(seed, epoch)`: nothing to call |
| `shuffle=False` | `Plan(shuffle=forebay.Shuffle.NONE)`: storage order every epoch |
| `DistributedSampler(num_replicas, rank)` | `Plan(world_size=size, rank=rank)`; each rank reads a contiguous `global_batch_size // world_size` slice of every global batch ([Multi-GPU](multi-gpu.md)) |
| `Subset`, `random_split`, filtering | `Plan(where="split == 'train'")` over a column, or index separate datasets |
| a seeded `Generator` | `Plan(seed=)` |
| `len(loader)` | `plan.steps(e)`, `plan.epoch_bounds(e)`; `len(forebay.Epochs(pipe))` |
| one pass over the data | `for step, batch in pipe.epoch(e)` |
| `for images, labels in loader` | `for step, batch in pipe.epoch(e)`, then `batch["image"]`, `batch["label"]` |
| `for epoch: for batch in loader` | `for step, batch in pipe` runs forever; or one `pipe.epoch(e)` per epoch |

```python
--8<-- "snippets/migrate_pytorch_sampler.py"
```

```text
epoch 0 and 1: same rows True | different order True
Shuffle.NONE: epoch 0 == epoch 1 == [0, 1, 2] ... True
global batch 64 on 2 ranks: slices of 32 == the 1-rank batch: True
forebay.Last.WRAP: step sizes [100, 100, 100, 100] | epochs of step 2 [0, 1]
forebay.Last.DROP: step sizes [100, 100, 100, 100] | epochs of step 2 [1]
forebay.Last.PARTIAL: step sizes [100, 100, 56, 100] | epochs of step 2 [0]
```

The snippet only plans. [`plan.view`][forebay.Plan.view] shows what a plan will read without
a GPU or any IO, and it is also how to compare shuffles before training
([Querying the plan](plan-view.md)).

**`DistributedSampler`.** torch hands rank `r` the indices `r, r + n, r + 2n, ...`. Unless `drop_last` is
set, it pads the epoch with repeated samples so that every rank has the same count. forebay's ranks read
slices of one global batch. The sequence of global batches is therefore the same for 1, 2 or 8 GPUs, and the
run can resume on a different number of GPUs, except under `batching=forebay.Budget(...)` ([Resume](#resume)). Nothing is padded: the stream is continuous, and every rank
runs the same number of steps. The global batch must divide by the world size, and otherwise forebay raises
`ValueError`.

**`drop_last`.** The plan's `last=` setting says what an epoch's last step holds when the epoch is not a
multiple of the batch. The default, `forebay.Last.WRAP`, has no counterpart in torch. The last step carries
on into the next epoch, as above with 56 items of epoch 0 and 44 of epoch 1, so every step is full and every
sample is used once per epoch. `forebay.Last.DROP` is `drop_last=True`. `forebay.Last.PARTIAL` is
`drop_last=False`: it gives a smaller last batch, so one pass over an evaluation set covers every item
exactly once. Unlike `DistributedSampler`, `PARTIAL` does not pad the ranks to equal counts. The last
step's items go to the first ranks, and the others get fewer items or none.

**Epoch loops.** `for step, batch in pipe` is one iteration that never ends, so the sources are started
once, and you run validation when `step` reaches an epoch bound. `pipe.epoch(e)` is a fresh iteration of
exactly that epoch's steps. It pays the start-up again, and `explain()` prints the time to the first
batch. Each iteration starts at the pipeline's resume point, which is step 0 unless you loaded a state.

### `WeightedRandomSampler`

`WeightedRandomSampler(weights, num_samples, replacement=True)` draws i.i.d. from a weight per sample. A
plan instead holds the *expected uses per epoch* of each row and spreads them over the epoch. Its weights
come from a term over attributes rather than a per-sample list:

```python
--8<-- "snippets/migrate_pytorch_weighted.py"
```

```text
WeightedRandomSampler   [97, 107, 101, 95]
Balance('kind')          [100, 100, 100, 100]
Balance('kind', 0.5)     [174, 112, 79, 35]
RepeatFactor('kind',0.2) [240, 100, 64, 28]
```

The rows are the class counts of one epoch of 400 samples. As stored, the epoch holds 240 cats, 100 dogs,
50 foxes and 10 owls.

- `forebay.Balance("kind")` is `1 / count` weighting, which draws every class equally often: here exactly
  100 each, where torch's i.i.d. draws scatter around 100. Its `alpha` interpolates toward the stored
  proportions.
- `forebay.RepeatFactor` is detectron2's LVIS repeat-factor sampling.
- `forebay.Weight("quality")` uses a numeric column as the weight.

Terms multiply. When weights are given, `epoch_size=` sets the number of uses, like torch's `num_samples`.
Rarely drawn rows are re-read, so over a remote store, use a window plan to serve repeats from a resident
pool ([Sampling and balance](../concepts/sampling.md)).

## Batches and collate

`collate_fn` stacks samples into a batch. A forebay source makes the batch directly, so the built-in sources
have nothing to collate. `batch["image"]` is `uint8 [B, 3, H, W]`, or the `.transform` output, and
`batch["label"]` is `int64 [B]`. The dataset columns you ask for with
[`forebay.Fields`][forebay.Fields] come along.

The sizing transforms make variable-size images fixed-size, with a crop and resize, letterboxing, aspect
buckets, or short-edge detection canvases ([Images](images.md#sizing-and-cropping)). Audio can instead be batched by a budget
(`Plan(batching=forebay.Budget(...))`). Where torch code post-processes a batch, use `.map(fn)`, which runs `fn(batch) -> batch`
on the batch dict with its GPU work overlapped on a side stream. A `forebay.Python` source takes `collate=` for a
custom collate of your function's results.

!!! warning "torchvision v2 transforms on a batch"
    A torchvision v2 transform called on a batched tensor draws **one** set of random parameters for the whole
    batch. Applying `RandomResizedCrop`, `ColorJitter` or a flip in a `.map` therefore gives every sample the same
    crop and the same jitter. forebay's ops draw per sample; use them, or a
    [custom kernel](kernels.md) for what is missing.

## Workers, prefetch, determinism

There are no worker processes. Native threads read and decode, a planner runs `lookahead` batches ahead,
and a pool of `max_batches_out` finished batches is handed to your CUDA stream through a ready event. There
is no pickling, there are no shared memory segments, and there is no worker start-up per epoch.
[Threads, lookahead and the hand-over](../concepts/model.md#threads-lookahead-and-the-hand-over) maps the
knobs and explains what a saved [`forebay.Tuning`](../concepts/tuning.md) adds.

Changing the number of torch workers can change which generator supplies each sample's random draws.
Forebay's built-in transforms use the sample's draw key and the operation. This example checks that
changing thread and prefetch settings preserves both rows and pixels.

```python
--8<-- "snippets/migrate_pytorch_workers.py"
```

```text
3 steps: the same rows and pixels with threads=2 lookahead=2 and threads=8 lookahead=8
Tuning(loader.threads=4, loader.lookahead=6, image.staging_buffers=8)
```

[Do the batches depend on the worker count?](#do-the-batches-depend-on-the-worker-count) measures this against
a `DataLoader` at 0 to 8 workers. Pick the thread count for the machine, not the model. `forebay.tune(pipe)` sweeps the loader and IO knobs
on your machine and saves a profile ([Tuning](../concepts/tuning.md)).
[Choosing settings](../concepts/performance.md) says what to set for each setup, in particular for several
GPUs per machine.

## Resume

With a plain `DataLoader`, one way to resume is to recreate the epoch and skip the batches already trained on.
A stateful sampler or `torchdata`'s `StatefulDataLoader` can save progress instead. Check how your transforms
restore their randomness. [The resume comparison](#resume-in-the-middle-of-an-epoch) tests both approaches
against forebay. Save the pipeline state alongside the model and optimizer.

```python
torch.save(
    {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "data": pipe.state_dict(),
    },
    "ckpt.pt",
)

# Restore all three before starting the next iteration.
state = torch.load("ckpt.pt")
model.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
pipe.load_state_dict(state["data"])
```

`state_dict()` is a plain dict. It holds the next step, the position in this rank's stream, the
data-parallel layout, and a fingerprint of the plan that `load_state_dict` checks. The augmentation draws
are keyed to the samples' draw keys, so the resumed run sees the same batches as the uninterrupted one
([Exact resume](../concepts/model.md#exact-resume)). Save the state at the same training step as the model.
Each new iteration starts at the loaded resume point.

What resumes where depends on the plan and the rank layout:

| saved on, loaded on | plan | resumes |
|---|---|---|
| the same world size | any | exactly, at the saved position in this rank's stream (after skipped unreadable items too) |
| another world size | any other: shuffles, weights, windows, fixed-size duration buckets, tokens | at the saved global step: the global batches are the same on any world size, and each rank takes its slice |
| another world size | audio [`forebay.Budget`][forebay.Budget] | refused: `load_state_dict` raises `ValueError` |

A budget's batches depend on the world size. Each rank's batch holds at most `global_batch_size // world_size`
clips, and a step takes one budgeted batch per rank. With twelve 250 ms clips in order, a global batch of 12
and `Budget(seconds=0.5)`, two ranks deliver clips [0, 1] and [2, 3] at step 0; one rank delivers [0, 1] at
step 0 and [2, 3] at step 1. Step 1 on one rank would repeat [2, 3] rather than continue at clip 4, so the state
is refused there. Resume such a run on the world size it was saved on.

Resuming is deterministic replay of the plan, which is not always a constant-time seek. A plain plan computes
step `s`'s items directly. Duration buckets and budgets group items by scanning the stream in order, so their
resume replays that scan from step 0 to the saved step. The replay is planning only, with no reads, but its
time grows with the step.

The batches repeat exactly only as far as their draws come from forebay. Built-in transforms draw from each
sample's draw key. A `forebay.Python(fn)` source or `.map(fn)` that draws from Python's `random`, NumPy's or torch's global
generator, or from state kept between calls (a counter, a cache, an RNG held by the function), gets other
draws after a resume, and other draws on another thread count, because forebay runs a `forebay.Python` source on several
threads in no fixed order. Draw from `sample["draw"]` or `batch["draw"]` with `forebay.random.uniform(draw,
op, k)` and keep the function free of state that carries from one call to the next.

## Transforms

forebay's image ops run on the GPU, on the whole batch, after decode; the crop runs during decode. The
table maps the common ones. "Same" means that the op's docstring states those semantics, and that the op is
checked against the library's own functional implementation. `forebay.augment.reference` is the oracle that
the fused path must match ([Transforms](augment.md#the-op-catalogue)). "Closest" means a comparable op
that was not compared parameter by parameter. The draws always come from forebay, not from the library's
RNG. The parameters are in the [API reference](../reference/augment.md).

| from | forebay | exactness |
|---|---|---|
| torchvision `RandomResizedCrop(size, scale, ratio)` | `forebay.RandomResizedCrop(size, scale, ratio)` | same distribution of boxes; forebay's footprint-averaged bilinear resample (or `interpolation=forebay.Interpolation.BICUBIC`, PIL's antialiased bicubic) |
| `Resize(n)` + `CenterCrop(m)` | `forebay.Resize(n)`, `forebay.CenterCrop(m)` | same region, up to rounding: forebay centres the crop exactly, while torchvision rounds the resized size and the crop offset to whole pixels, so the two crops can sit up to half an output pixel apart |
| `Resize((h, w))` | `forebay.Resize((h, w))` | squashes; `fit=forebay.Fit.CONTAIN` keeps the aspect with black bars |
| `RandomHorizontalFlip`, `RandomVerticalFlip` | `forebay.HFlip`, `forebay.VFlip` (an `HFlip` right after a `RandomResizedCrop` runs in the decoder) | same |
| `ColorJitter` | `forebay.ColorJitter` | same as v2 on tensors (functional arithmetic, per-sample random order); v1 on PIL images rounds each step to whole levels, about one level away |
| `RandomGrayscale` | `forebay.RandomGrayscale` | same |
| `GaussianBlur` | `forebay.GaussianBlur` | same |
| `RandomAffine`, `RandomRotation` | `forebay.RandomAffine` (rotation, translation, scale, shear) | same (uniform) |
| `Normalize` | `forebay.Normalize` (`bgr=True` writes BGR) | same |
| `RandomErasing` | `forebay.RandomErasing` | same (timm's `const` / `rand` / `pixel` modes) |
| `ToTensor`, `ConvertImageDtype` | automatic: `.transform` writes `float32` in `[0, 1]` (or the `Normalize` range); `dtype=torch.bfloat16` | |
| v2 `MixUp`, `CutMix` | [`.mixup(forebay.Mixup(...))`][forebay.Pipeline.mixup] | timm's `Mixup` semantics (Beta draws, soft `batch["target"]`), not v2's `MixUp` / `CutMix` classes; the local batch must be even |
| `RandomAdjustSharpness`, `RandomPosterize`, `RandomSolarize`, `RandomEqualize`, `RandomAutocontrast` | only inside `forebay.RandAugment`'s timm op set | not standalone |
| `RandAugment` (torchvision) | `forebay.RandAugment` | timm's `rand-m9-mstd0.5-inc1`, not torchvision's op set |
| `AutoAugment`, `TrivialAugmentWide`, `AugMix` | none | `.map`, a kernel, or a `forebay.Python` source with the torchvision transform on CPU |
| `RandomCrop`, `Pad`, `RandomPerspective`, `ElasticTransform`, `RandomIoUCrop`, `SanitizeBoundingBoxes` | none | `RandomScaleCrop` is scale-then-crop (RAFT's), not `RandomCrop`; boxes and points follow the geometry but are not clipped or dropped |
| `Lambda`, custom `nn.Module` transform | [`.map`][forebay.Pipeline.map] (batch, torch) or [`.kernel`][forebay.Pipeline.kernel] (Triton) | [Custom kernels and .map](kernels.md) |
| timm `RandAugment('rand-m9-mstd0.5-inc1')` | `forebay.RandAugment(m=9, mstd=0.5)` | same, except bilinear only (timm picks bilinear or bicubic per op) |
| timm `RandomErasing(mode='pixel')`, `Mixup` / `CutMix` | `forebay.RandomErasing(mode=forebay.EraseMode.PIXEL)`, `forebay.Mixup(...)` | same |
| timm `Resize(crop_pct)` + `CenterCrop` (eval) | `forebay.Resize(int(size / crop_pct))`, `forebay.CenterCrop(size)` | same region, up to the rounding above |
| albumentations `HorizontalFlip`, `VerticalFlip`, `Affine` / `ShiftScaleRotate`, `ColorJitter`, `ToGray`, `GaussianBlur`, `Blur`, `RandomGamma`, `GaussNoise`, `CoarseDropout`, `Normalize` | `HFlip`, `VFlip`, `RandomAffine`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, `BoxBlur`, `RandomGamma`, `RandomNoise`, `Occlude`, `Normalize` | closest, per op; `Blur` / `BoxBlur` reflect-101 as OpenCV |
| albumentations masks, bboxes, keypoints (`additional_targets`) | `role=` and `belongs_to=` on the source, or `.map(fn, targets={key: forebay.Target(forebay.Role..., belongs_to="image")})` | masks (nearest), boxes, points, depth, flow and camera matrices follow the geometry by role |
| albumentations anything else (`CLAHE`, `GridDistortion`, `MotionBlur`, `ImageCompression`, `RandomBrightnessContrast`, ...) | none | `ColorJitter(brightness=, contrast=)` is the nearest to `RandomBrightnessContrast`; the rest are a kernel or `.map` |

Ops apply in one fixed order: geometric, `RandAugment`, colour, blur, noise, `Normalize`, erasing and
occlusion. Listing them out of order is an error. A `Compose` that puts a colour op before a flip or an
affine cannot be written that way, because the geometric op runs first. The [zoo](../examples/index.md)
pipelines are checked to deliver the same batches as their canonical loaders.

## What has no forebay equivalent

- **A `Dataset` object you index in Python at run time.** `ds[i]` on a `forebay.Dataset` returns the row's
  manifest record, not decoded data. There is no `random_split` over objects, and no `ConcatDataset` of
  arbitrary classes. A dataset is a manifest built once. `forebay.Python` calls
  your code per sample, but each sample must be addressable by a row of the manifest.
- **`IterableDataset` and unbounded streams.** The plan needs the sample count and positions, so a source
  is indexed first. WebDataset shards, TFRecord files and JSONL files are indexed in place
  ([Getting data in](ingest.md)). A generator that produces samples on the fly, or a stream of unknown
  length, has no source.
- **Custom Python samplers and `batch_sampler`.** The order comes from the plan's arguments: the shuffle
  mode, filters, weights, rules, units and windows. The plan is fixed ahead of the step, so a sampler that
  needs state from the training loop, such as online hard example mining or curriculum learning by loss,
  cannot steer it within an epoch. Between epochs it can: build each epoch's `Plan` with weights from what
  the epoch before measured ([Sampling steered by training](../concepts/sampling.md#sampling-steered-by-training)
  has a working example), or update a filter or weights over [annotations](annotations.md) between runs.
- **`drop_last`.** Use `Plan(last=forebay.Last.DROP)` or `forebay.Last.PARTIAL`. The default carries the
  last step into the next epoch ([above](#samplers-shuffling-epochs)).
- **Per-batch collate functions for built-in sources**, `worker_init_fn`, `get_worker_info`, `timeout` and
  `multiprocessing_context`. There are no worker processes.
- **Ops not in the table.** These include `AutoAugment`, `TrivialAugment`, `AugMix`, elastic and optical
  distortions, and 3D augmentation ops. Volumes come through [`forebay.Boxes`](augment.md#boxes-of-volumes-3d) without
  them.
- **Arbitrary decoders.** The sources decode JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC, H.264, HEVC, AV1, VP9,
  VP8, MPEG-4 Part 2, FLAC, WAV, AAC and raw tensors ([Getting data in](ingest.md#blobs-codecs-and-kinds)). Other formats are `OPAQUE` bytes for
  `forebay.Bytes` or `forebay.Python`.
- **Sharing a loaded dataset between runs.** Pipelines share nothing in memory, so two pipelines over one
  dataset each read and decode it
  ([Choosing settings](../concepts/performance.md#several-models-or-experiments-per-gpu)).
