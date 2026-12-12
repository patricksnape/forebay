# Coming from torch DataLoader

A typical `torch.utils.data` input has three parts. A `Dataset` decodes and transforms one sample in
`__getitem__`. A sampler decides the order, shuffling, rank slicing and weights. A `DataLoader` collates the
samples into batches using worker processes.

forebay keeps the same three jobs but splits them differently. The [`Dataset`][forebay.Dataset] is a
manifest of where every sample's bytes are. The [`Plan`][forebay.Plan] decides every step's items ahead of
time. The [`Pipeline`][forebay.Pipeline] decodes and augments whole batches on native threads.

The first half of this page helps decide whether to switch and where to start. It shows what a planned loader
knows that a `DataLoader` does not, gives a first step and a stopping point for each kind of existing loader, and
measures both loaders on the same training jobs. The second half maps each piece of the torch version to its
forebay counterpart, runs both on the same toy data, and lists what has no counterpart. A coding agent can do the
conversion for you and check the result: see [Coding agents](agents.md).

## What can the loader know before this step?

A `DataLoader`'s sampler knows the indices of every future step: a seeded `RandomSampler` is a permutation fixed
before the epoch starts. What the loader cannot know is what an index costs. `__getitem__(i)` opens a file, reads
some bytes, decodes them and draws random parameters, and none of that is visible until a worker runs the call.
The loader therefore cannot merge two samples' reads, cannot start a read before a worker takes the index, and
cannot record which random draws a sample got.

forebay's manifest records each sample's file, byte offset and length, and the plan fixes every step's rows from
the seed. Before training reaches a step, forebay knows the step's byte ranges, merges the ones that touch, and
issues the requests `lookahead` steps ahead. The trace below plans step 0, a batch of four samples, in four
ways and prints what each reads. Nothing is read or decoded:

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

The "bytes in hand" times are [`PlanView.estimate`][forebay.plan_view.PlanView.estimate]'s model of one request
stream to an object store at 25 ms per request, not a measurement.

- **What the manifest adds.** Step 0's rows map to byte ranges before anything is read. Under the global shuffle
  of the packed file, rows 43 and 44 are neighbours, so their two ranges go out as one request: 3 requests for 4
  samples.
- **What the layout changes.** With [`forebay.Runs(4)`][forebay.Runs] over the same file, the step's four rows
  are adjacent, and one request reads them all. One stream has the step's bytes after 25 ms instead of 75 ms.
- **What stays expensive.** The toy images indexed in place are one file each, so every order costs one request
  per sample. Scattered rows of a packed file are separate requests too. Planning issues those requests early,
  while earlier steps train, but it does not remove them. Rewriting the layout does: see
  [Priming](../concepts/priming.md).
- **What planning does not explain.** A different decoder, a smaller stored image or another shuffle changes
  throughput by itself. When you compare two loaders, change one of these at a time, and credit each speed-up to
  the change that caused it.

## Where to start, and when to stop

Each row is a starting point, the smallest change that tests forebay on it, and the evidence that decides the next
step. Stop when the model stays fed: a faster loader does not make a GPU-bound step faster.

| Starting point | Smallest useful change | Evidence for the next decision |
|---|---|---|
| Files, shards or a table you already have | Index them in place with [`forebay.index.files`][forebay.index.files], [`forebay.index.table`][forebay.index.table] or [`forebay.index.shards`][forebay.index.shards], keeping stable source IDs. Keep custom per-sample logic in [`.python`][forebay.Pipeline.python] and batch post-processing in [`.map`][forebay.Pipeline.map]. | Compare IDs, labels, shapes, the last batch of an epoch and a resume with the current loader. Run [`explain()`](../concepts/explain.md) during real training. Stop if the model already stays fed. |
| A trusted `Dataset` that builds deterministic samples | Convert it once with [`forebay.index.from_loader`][forebay.index.from_loader] ([Bring your own loader](custom-loaders.md#convert-an-existing-loader)). Move random augmentation out of `__getitem__` first. Budget disk for the written copy. | Compare samples by source ID. The randomness check reads only the first samples twice, so test later records as well. Do not write shuffled batches, and do not freeze a random crop into the data. |
| Expensive Python work per sample | Replace one measured bottleneck at a time with a native stage. Keep the other stages and the trainer fixed. | Compare CPU time, samples per second through the model, and the wait `explain()` reports. Deterministic outputs must be equal; random ones must match in distribution within stated tolerances. |
| Many small reads, or the same media decoded every epoch | Inspect the plan with [`plan_view`](plan-view.md), estimate the storage, then try [priming](../concepts/priming.md) on a representative subset. | Check the mapping back to source rows and the fidelity of the primed copy. Report changes to order or augmentation separately. Retune only after measuring the layout change by itself. |
| Samples chosen by the model within an epoch (online hard example mining, curriculum by loss) | Keep the current loader for that workload. | Revisit when the choice can be made between epochs ([Sampling steered by training](../concepts/sampling.md#sampling-steered-by-training)). |

### Does a conversion pay for itself?

A one-time conversion costs preparation time once and saves time on every pass over the data. Divide the
preparation time by the time saved per pass. Measure the pass through the model, not the loader alone: when the
model is the slower side, a faster loader saves nothing. When the saving per pass is zero or negative, the
conversion has no payback.

MNIST from [mnist_from_loader](../examples/mnist_from_loader.md) has a measured answer. `from_loader` writes the
60,000 training images in 4.4 s (51 MB), and a pass is 60,000 samples through the example's network, at the training
rates measured [below](#throughput-and-the-trainers-wait) on a Ryzen 5 3600 with an RTX 2060 SUPER. With forebay a
pass takes 2.6 s:

| torch loader | a pass | saved per pass | passes to pay back 4.4 s |
|---|---|---|---|
| 0 workers | 8.4 s | 5.8 s | 0.8 |
| 1 worker (the example's setting) | 7.5 s | 4.9 s | 0.9 |
| 2 workers | 4.1 s | 1.5 s | 2.9 |
| 4 workers | 2.8 s | 0.16 s | 28 |
| 6 workers | 2.8 s | 0.19 s | 23 |
| 8 workers | 2.8 s | 0.21 s | 20 |

Against the example's own single worker the conversion pays back within the first pass. Against 4 or more workers it
needs 20 to 28 passes, more than the example's 14 epochs, so it does not pay back within that run: the model, not
the loader, sets the pace there. The `image` workload below needs no conversion: indexing its folder in place takes
1.3 s, and its passes are 1.6 s or more shorter than the reference's at any worker count, so it pays back within the
first pass.

### Language models and fine-tuning

Text training has its own route. [Supervised fine-tuning](language-models.md#supervised-fine-tuning) tokenizes
prompt and response records once with [`forebay.index.tokenize`][forebay.index.tokenize] and packs them with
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

forebay does not call a torch `Dataset` during training. A `Dataset` enters forebay once, through
`forebay.index.from_loader`, and a function that no lane covers runs in `.python` or `.map`, but there is no adapter
that runs `__getitem__` in worker processes every epoch. This section measures what that design costs a
`DataLoader`, and where it costs nothing.

**Setup.** One machine: a Ryzen 5 3600 (6 cores, 12 threads), 32 GB of RAM, an RTX 2060 SUPER (8 GB) and a Crucial
MX500 SATA SSD, with the data in the page cache. Two zoo workloads, each the zoo's reference loader next to its
forebay version:

| | `image` | `mnist` |
|---|---|---|
| data | ImageNet-500/100's train folder: 14,959 JPEGs, at most 500 px on the longer side | MNIST's 60,000 training images |
| torch loader | [image_cls_timm](../examples/image_cls_timm.md)'s timm transform in an `ImageFolder`: bicubic `RandomResizedCrop(224)`, flip, RandAugment m9, `Normalize` and `RandomErasing(0.25)`, in batches of 256 float32 images (154 MB) | [mnist_from_loader](../examples/mnist_from_loader.md)'s PyTorch example: torchvision's `MNIST` with `ToTensor` and `Normalize`, in batches of 64 |
| `DataLoader` settings | shuffled, `pin_memory=True`, `drop_last=True`; with workers, `persistent_workers=True` and `prefetch_factor=4`, as the zoo's benchmark sets them | shuffled, `pin_memory=True`; with workers, `persistent_workers=True` and `prefetch_factor=2` |
| forebay | the zoo pipeline without Mixup, on the folder indexed in place | the zoo pipeline, on the dataset `from_loader` wrote |
| training step | ResNet-18, channels-last, fp16 autocast, SGD: 1,318 samples/s on a batch already on the GPU | the example's network with Adadelta: 28,735 samples/s on a batch already on the GPU |

Every configuration runs in a fresh process, three times back to back; the tables give the median, with the range
in brackets where it matters. Each run times at least 20 s and 10 batches after a warm-up of 10 batches or 10 s,
and runs for at least one epoch for the memory figures. The process start method is fork, Linux's default. The
processes may use all 12 CPUs, under a 14 GB cgroup memory limit (12 GB for `mnist`), with `RLIMIT_MEMLOCK` at
8 MB. The wait is the time each `next()` takes in the training loop, the copy to the GPU included; the loop reads
the loss every step, as a loop that logs it does. To reproduce, run `python bench/migrate/workers.py sweep image`,
then `python bench/migrate/workers.py report image`, and the same for `mnist`.

### Throughput and the trainer's wait

`image`, in samples per second. "Alone" is the loader with no training; "with ResNet-18" is the training loop:

| loader | alone | first batch | with ResNet-18 | trainer waits | longest waits (p99) |
|---|---|---|---|---|---|
| torch, 0 workers | 277 (274 to 279) | 2.3 s | 234 (222 to 237) | 80% of the time | 1,026 ms |
| torch, 1 worker | 265 (263 to 267) | 2.6 s | 272 (267 to 284) | 77% | 797 ms |
| torch, 2 workers | 535 (534 to 566) | 2.7 s | 519 (509 to 523) | 58% | 641 ms |
| torch, 4 workers | 929 (928 to 943) | 3.2 s | 1,002 (953 to 1,008) | 17% | 538 ms |
| torch, 6 workers | 1,242 (1,180 to 1,261) | 2.9 s | 1,107 (1,090 to 1,116) | 8% | 291 ms |
| torch, 8 workers | 1,328 (1,320 to 1,340) | 4.1 s | 1,067 (1,048 to 1,075) | 10% | 323 ms |
| forebay, 1 thread | 2,219 (2,206 to 2,222) | 0.6 s | | | |
| forebay, 2 threads | 4,335 (4,298 to 4,368) | 0.6 s | | | |
| forebay, 4 threads | 8,347 (8,268 to 8,403) | 0.6 s | | | |
| forebay, 6 threads | 11,852 (11,751 to 11,947) | 0.5 s | | | |
| forebay, 8 threads | 13,951 (13,907 to 13,987) | 0.5 s | | | |
| forebay, default (12 threads) | 16,495 (16,434 to 16,547) | 0.5 s | 1,253 (1,253 to 1,253) | 0% | 2.8 ms |

- Alone, forebay is 12 times faster than the best worker count. Most of that is not planning: forebay decodes JPEG
  on native threads at a reduced scale for the crop, and runs RandAugment, `Normalize` and erasing on the GPU, while
  the reference runs PIL and torchvision per sample in Python.
- With the training step, the gap is 13%: 1,253 against 1,107 samples per second, and the step alone runs 1,318. On
  this GPU, ResNet-18 sets the pace once the reference has 6 workers. A larger model would close the gap.
- Workers beyond the cores stop helping the training loop: 8 workers deliver more alone but train slower than 6,
  because they compete with the training process for the 6 cores.
- Workers hand over batches in bursts. At 6 workers alone the median wait is 0.2 ms, but one wait in twenty is
  over a second, while a worker finishes a whole batch. forebay's waits stay near its average, because its threads
  share every batch.

`mnist`, where each sample is a 28 x 28 image and the work per sample is small:

| loader | alone | first batch | with the network | trainer waits | longest waits (p99) |
|---|---|---|---|---|---|
| torch, 0 workers | 9,722 (9,705 to 9,725) | 0.9 s | 7,119 (7,115 to 7,163) | 72% of the time | 7.7 ms |
| torch, 1 worker | 8,355 (8,244 to 8,371) | 1.0 s | 8,005 (7,884 to 8,111) | 65% | 25.1 ms |
| torch, 2 workers | 16,062 (15,640 to 16,235) | 1.0 s | 14,652 (14,626 to 14,734) | 37% | 14.3 ms |
| torch, 4 workers | 28,108 (27,850 to 28,416) | 1.0 s | 21,687 (21,479 to 21,693) | 8% | 1.3 ms |
| torch, 6 workers | 34,591 (34,209 to 34,788) | 1.0 s | 21,399 (21,398 to 22,118) | 7% | 0.4 ms |
| torch, 8 workers | 40,229 (40,206 to 40,349) | 1.1 s | 21,249 (20,885 to 21,693) | 8% | 0.4 ms |
| forebay, 1 thread | 123,179 (120,169 to 124,546) | 0.25 s | | | |
| forebay, default (12 threads) | 174,873 (174,387 to 174,887) | 0.25 s | 22,982 (22,979 to 23,383) | 14% | 0.5 ms |

From 4 workers on, the reference feeds this network as well as forebay does: 21,687 against 22,982 samples per
second, with the step alone at 28,735. At this batch size the hand-over of each batch is what the loop waits for:
forebay's `next()` takes about 0.4 ms, 14% of its 2.8 ms step, and the reference's about 0.25 ms at 4 workers.

### Memory

`image`, during the training runs. PSS (proportional set size) counts a page shared by several processes once,
split between them, so it is the memory the process tree adds to the machine:

| loader | peak PSS of the process tree | of which pinned host memory | shared memory, rise | GPU memory |
|---|---|---|---|---|
| torch, 0 workers | 2.4 GB | 0.5 GB | 0.5 GB | 4.3 GB |
| torch, 2 workers | 3.0 GB | 1.0 GB | 1.2 GB | 4.3 GB |
| torch, 4 workers | 5.6 GB | 3.1 GB | 3.6 GB | 4.3 GB |
| torch, 6 workers | 8.3 GB | 5.9 GB | 6.2 GB | 4.3 GB |
| torch, 8 workers | 10.1 GB | 7.4 GB | 7.7 GB | 4.3 GB |
| forebay, default | 2.2 GB | 0.2 GB | 0.4 GB | 5.4 GB |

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
- **forebay uses more GPU memory.** It decodes and augments on the GPU, which costs 1.2 GB more than the reference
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

The sampler runs in the main process, so the order never depends on the workers. The augmentation does: torch seeds
each worker from a base seed and the worker's id, so the same sample gets a different crop and RandAugment ops at
another worker count, while a fixed worker count repeats. The reference becomes independent of the worker count when
`__getitem__` seeds Python's, NumPy's and torch's generators from the seed and the sample's index before it
transforms (the "keyed" row). forebay draws from each sample's draw key, so this holds without any code
([Randomness](../concepts/randomness.md)).

### Resume in the middle of an epoch

Each loader was interrupted after 20 of `image`'s 58 steps, resumed in a new loader, and its next 4 batches compared
with an uninterrupted run, three times:

| loader | checkpoint | saving it | to the first resumed batch | next 4 batches |
|---|---|---|---|---|
| torch `DataLoader`, 6 workers: start the epoch again with the same seed and skip 20 batches | none | | 5.2 s | the same samples and pixels |
| torchdata `StatefulDataLoader`, 0 workers | 6,953 bytes | 0.19 ms | 1.0 s | the same samples, other pixels |
| torchdata `StatefulDataLoader`, 6 workers | 7,337 bytes | 0.02 ms | 1.6 s | the same samples, other pixels |
| forebay `state_dict()` | 1,837 bytes | 0.01 ms | 0.7 s | the same samples and pixels |

- Skipping batches gives exact batches, but it decodes and augments every skipped batch, so its cost grows with the
  position in the epoch: 5.2 s to reach step 20 of 58 here.
- `StatefulDataLoader` restores the sampler, so the samples are right, but not the generators that drew the
  augmentation, so every resumed sample gets another crop. Keying the draws by sample, as in the section above,
  makes them repeat.
- forebay's state is the step and position. The plan and the draw keys rebuild the rest, so the resumed batches
  are the uninterrupted run's.

### Where the DataLoader is enough

The reference ties or wins in these cases, measured above:

- **The model sets the pace.** On `mnist` the reference at 4 to 8 workers trains within 6% of forebay. On `image`,
  ResNet-18 on this GPU keeps the reference at 6 workers within 13% of forebay, although forebay alone delivers 12
  times as much. A heavier model removes the difference. `pipe.ceiling(train_step)` and `explain()` say which side
  a run is on.
- **A cheap workload at the right worker count.** MNIST at 4 workers already delivers what the model takes, and
  more workers change nothing.
- **The conversion would not pay back.** Against the reference at 4 or more workers, converting MNIST pays back
  after about 20 passes, more than the example's 14 epochs ([Does a conversion pay for
  itself?](#does-a-conversion-pay-for-itself)).
- **Memory on small samples.** On `mnist` the reference's process tree is smaller than forebay's, whose pinned
  staging buffers are a fixed cost.
- **Resume without random augmentation.** MNIST's transforms draw nothing, so `StatefulDataLoader` resumes exactly,
  and reaches its first resumed batch sooner than forebay (0.04 s at 0 workers against 0.11 s).
- **Samples chosen within an epoch** from training state, which a plan cannot express.

### Why forebay does not run a Dataset each epoch

- **Memory grows with the workers.** Every worker keeps whole batches in flight, built in shared memory and copied
  again to pinned memory. At the reference's fastest training setting the process tree took 8.3 GB against
  forebay's 2.2 GB.
- **Every batch is copied twice on the host, as float32.** A worker collates a batch into shared memory, the
  pinning thread copies it into pinned memory, and then it crosses PCIe. forebay moves 8-bit crops and makes the
  float batch on the GPU.
- **The batches change with the worker count, and only a replay resumes them exactly.** Fixing both needs draws
  keyed by sample, which is how forebay draws already.
- **Reads that are opaque cannot be planned.** `__getitem__` hides which bytes a sample needs until it runs, so no
  read is merged, started early or reordered ([What can the loader know before this step?](#what-can-the-loader-know-before-this-step)).
- **Start-up and burst waits.** The first batch took 2.3 to 4.1 s, against 0.5 s, because one process makes each
  batch of 256 sample by sample after the workers start. Later batches arrive in bursts.

What forebay offers instead keeps your code: convert a deterministic `Dataset` once with `from_loader`, run the odd
custom step in `.python` or `.map`, and replace the slow stages with native ones one at a time
([Where to start, and when to stop](#where-to-start-and-when-to-stop)).

## What corresponds to what

| torch | forebay |
|---|---|
| `Dataset` with `__getitem__` over files | [`forebay.index.files`][forebay.index.files] / [`forebay.index.table`][forebay.index.table] (a manifest, nothing copied); per-sample Python: [`Pipeline.python`][forebay.Pipeline.python]; a `Dataset` that cannot be indexed in place: convert it once with [`forebay.index.from_loader`][forebay.index.from_loader] ([Bring your own loader](custom-loaders.md#convert-an-existing-loader)) |
| `ImageFolder(root)`, classes from folder names | `forebay.index.files(ds, "root/**/*.jpg", path=forebay.index.IMAGE_FOLDER)` (the same classes and codes); other layouts, such as class / session / frame: [`forebay.index.Template`](ingest.md#fields-from-paths) |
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
`forebay.index.files("data/ds", "data/images/**/*.jpg", path=forebay.index.IMAGE_FOLDER)`. This labels samples by their directory
names, as `ImageFolder` does:

```python
--8<-- "snippets/migrate_pytorch_forebay.py"
```

```text
4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.19 std 1.18 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.15 std 1.22 labels [64, 64, 64, 64]
batch keys: ['crop', 'epoch', 'failures', 'flip', 'image', 'label', 'position', 'row', 'skipped']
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
- There is no epoch loop. `pipe.steps_per_epoch(e)` is the number of steps in epoch `e`, and `pipe.epoch(e)` iterates one
  epoch's steps. The plan's `last=` setting replaces `drop_last` ([below](#samplers-shuffling-epochs)).
- A batch is a `dict`, not a tuple. It holds `batch["image"]` and `batch["label"]`, both already on the
  device and ready on your current CUDA stream. It also holds `row`, the dataset row of each sample, which
  is the key back to your own data, as well as `position` and the failure counters
  ([What a batch contains](../concepts/model.md#what-a-batch-contains)). A loop written
  `for images, labels in loader` becomes `for step, batch in pipe.epoch(e)` with
  `images, labels = batch["image"], batch["label"]` as its first line.
- There is no `.cuda(non_blocking=True)`, because the batch is made on the GPU. `pin_memory` has no
  counterpart because there is no host batch to pin; the lanes stage into their own pinned buffers.

## DataLoader arguments

| `DataLoader(...)` | forebay | notes |
|---|---|---|
| `dataset` | `Plan(source)` | a [`Dataset`][forebay.Dataset] (manifest, Lance, S3) or [`Pack`][forebay.Pack] |
| `batch_size` | `Plan(global_batch_size=)` | **global**: with `DistributedSampler` torch's `batch_size` is per rank, forebay's `batch` is the sum over ranks (`batch = per_gpu * world_size`; it must divide) |
| `shuffle=True` | `Plan(shuffle=forebay.Shuffle.GLOBAL)` (default) | `shuffle=False` is `forebay.Shuffle.NONE`; the others trade randomness for fewer reads ([Shuffling and IO cost](../concepts/shuffle.md)) |
| `sampler`, `batch_sampler` | `Plan(where=, weights=, rule=, window=, units=, epoch_size=)` | declarative, not a Python object: see [Sampling and balance](../concepts/sampling.md) |
| `num_workers` | `forebay.tuning.Loader(threads=)` | threads in your process, default one per core of this process's CPU affinity / cgroup limit |
| `prefetch_factor` | `forebay.tuning.Loader(lookahead=, max_batches_out=)` | `lookahead`: batches planned and read ahead; `max_batches_out`: finished batches held |
| `pin_memory` | (always, internally) | |
| `persistent_workers` | (nothing to persist) | lanes start when iteration starts; see [epochs](#samplers-shuffling-epochs) |
| `collate_fn` | the lane's batch layout; `.map`; `.python(collate=)` | [Batches and collate](#batches-and-collate) |
| `drop_last` | `Plan(last=)` | `forebay.Last.DROP` is `drop_last=True`, `forebay.Last.PARTIAL` is `drop_last=False`; the default `forebay.Last.WRAP` fills the last batch from the next epoch ([Samplers, shuffling, epochs](#samplers-shuffling-epochs)) |
| `generator`, `worker_init_fn`, `multiprocessing_context` | `Plan(seed=)` | no processes; no worker state to seed |
| `timeout` | none | |

## Dataset and `__getitem__`

A map-style `Dataset` is a Python object that knows how to build sample `i`. forebay has no such object.
A dataset is a *manifest* that records where each sample's bytes are (file, offset and length) and holds its
scalar columns, such as labels, sizes, captions and attributes. The lanes read and decode those bytes. What
replaces `__getitem__` depends on what it did:

| `__getitem__` does | in forebay |
|---|---|
| opens a file, decodes an image, crops, resizes | `forebay.index.files` once, then `.image(...)` (the lane decodes, on native threads) |
| reads a label or metadata from a CSV / a list | `forebay.index.table(ds, rows, files=...)`: columns of the manifest, usable in `where=`, weights, `.fields(...)` ([Getting data in](ingest.md)) |
| reads several files per sample (a pair, a camera rig) | one `forebay.index.table` row with several `forebay.index.File()` columns; one lane per column |
| builds samples in ways no index describes (generated, joined from several sources, decoded by a library) | [`forebay.index.from_loader`][forebay.index.from_loader] writes every sample once into a forebay dataset, after checking that the samples are deterministic ([Bring your own loader](custom-loaders.md#convert-an-existing-loader)) |
| reads video clips, audio, tensors, 3D patches | the matching lane ([Video](video.md), [Audio](audio.md), `.tensor`, `.patches`) |
| calls a library on bytes or anything else | [`Pipeline.python(fn)`][forebay.Pipeline.python]: `fn(sample)` per sample on forebay's threads |

`.python` keeps your function and moves everything around it into forebay. forebay plans the step,
including the shuffle, ranks, weights and resume. It reads each row's bytes ahead with ranged, coalesced IO,
hands `fn` a dict with the bytes as zero-copy views, and collates the results. Here is a torch `Dataset`
over the toy files, and the same function as a `.python` stage:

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
  `forebay.tuning.Python`. `explain()` says when the function's threads are the limit. The built-in lanes
  have no such limit, and that is where the speed-ups in the [zoo](../examples/index.md) come from. `.python`
  is the escape hatch, not the fast path ([Custom kernels and .map](kernels.md#which-to-use)).
- The returned batch stays on the host unless you give a device.
- Dataset columns named with `.fields(...)` are keys of the sample dict. The collated batch holds them as
  arrays, with categories as `int64` and numbers in the dtype they were written with, as the built-in lanes deliver
  them.

Some existing `Dataset` classes cannot be turned into a manifest, such as one over a database cursor or an
in-memory structure. To keep using one, index its sample ids as a table, and look each sample up inside
`.python(fn)` by `sample["row"]`. The plan, ranks and resume then work on the ids.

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
| `len(loader)` | `pipe.steps_per_epoch(e)`, `pipe.epoch_bounds(e)`; `len(forebay.Epochs(pipe))` |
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

The snippet only plans. [`plan_view`][forebay.Pipeline.plan_view] shows what a pipeline will read without
a GPU or any IO, and it is also how to compare shuffles before training
([Querying the plan](plan-view.md)).

**`DistributedSampler`.** torch hands rank `r` the indices `r, r + n, r + 2n, ...`. Unless `drop_last` is
set, it pads the epoch with repeated samples so that every rank has the same count. forebay's ranks read
slices of one global batch. The sequence of global batches is therefore the same for 1, 2 or 8 GPUs, and the
run can resume on a different number of GPUs, except under an audio `forebay.Budget` ([Resume](#resume)). Nothing is padded: the stream is continuous, and every rank
runs the same number of steps. The global batch must divide by the world size, and otherwise forebay raises
`ValueError`.

**`drop_last`.** The plan's `last=` setting says what an epoch's last step holds when the epoch is not a
multiple of the batch. The default, `forebay.Last.WRAP`, has no counterpart in torch. The last step carries
on into the next epoch, as above with 56 items of epoch 0 and 44 of epoch 1, so every step is full and every
sample is used once per epoch. `forebay.Last.DROP` is `drop_last=True`. `forebay.Last.PARTIAL` is
`drop_last=False`: it gives a smaller last batch, so one pass over an evaluation set covers every item
exactly once. Unlike `DistributedSampler`, `PARTIAL` does not pad the ranks to equal counts. The last
step's items go to the first ranks, and the others get fewer items or none.

**Epoch loops.** `for step, batch in pipe` is one iteration that never ends, so the lanes are started
once, and you run validation when `step` reaches an epoch bound. `pipe.epoch(e)` is a fresh iteration of
exactly that epoch's steps. It pays the lane start-up again, and `explain()` prints the time to the first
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

`collate_fn` stacks samples into a batch. A forebay lane makes the batch directly, so the built-in lanes
have nothing to collate. `batch["image"]` is `uint8 [B, 3, H, W]`, or the `.transform` output, and
`batch["label"]` is `int64 [B]`. The dataset columns you ask for with
[`Pipeline.fields`][forebay.Pipeline.fields] come along.

The sizing transforms make variable-size images fixed-size, with a crop and resize, letterboxing, aspect
buckets, or short-edge detection canvases ([Images](images.md#sizing-and-cropping)). Audio can instead be batched by a budget
(`forebay.Budget`). Where torch code post-processes a batch, use `.map(fn)`, which runs `fn(batch) -> batch`
on the batch dict with its GPU work overlapped on a side stream. A `.python` lane takes `collate=` for a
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

The batches do not depend on any of these settings. torch seeds each worker's RNG from a base seed and
the worker id, so a random transform's draws depend on `num_workers`, and a resumed or reshuffled loader
repeats nothing. In forebay, every draw is a function of the sample's draw key (the seed and the sample's use) and the
op:

```python
--8<-- "snippets/migrate_pytorch_workers.py"
```

```text
threads=2 lookahead=2 vs threads=8 lookahead=8: True
Tuning(loader.threads=4, loader.lookahead=6, image.staging_buffers=8)
```

[Do the batches depend on the worker count?](#do-the-batches-depend-on-the-worker-count) measures this against
a `DataLoader` at 0 to 8 workers. Pick the thread count for the machine, not the model. `forebay.tune(pipe)` sweeps the loader and IO knobs
on your machine and saves a profile ([Tuning](../concepts/tuning.md)).
[Choosing settings](../concepts/performance.md) says what to set for each setup, in particular for several
GPUs per machine.

## Resume

A plain `DataLoader` cannot resume inside an epoch. You save the model and optimizer and restart the
epoch, skip the batches already trained on, or use `torchdata`'s `StatefulDataLoader`, which saves the sampler's
state. [Resume in the middle of an epoch](#resume-in-the-middle-of-an-epoch) measures all three. A forebay plan is a
function of the step, so resuming means starting at that step:

```python
torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, "ckpt.pt")
# later, on the same or (for most plans) another number of GPUs:
pipe.load_state_dict(torch.load("ckpt.pt")["data"])
```

`state_dict()` is a plain dict. It holds the next step, the position in this rank's stream, the
data-parallel layout, and a fingerprint of the plan that `load_state_dict` checks. The augmentation draws
are keyed to the samples' draw keys, so the resumed run sees the same batches as the uninterrupted one
([Exact resume](../concepts/model.md#exact-resume)). Save the state when you checkpoint, not when you
iterate, because every iteration starts at the resume point.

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
sample's draw key. A `.python(fn)` or `.map(fn)` that draws from Python's `random`, NumPy's or torch's global
generator, or from state kept between calls (a counter, a cache, an RNG held by the function), gets other
draws after a resume, and other draws on another thread count, because forebay runs `.python` on several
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
| `AutoAugment`, `TrivialAugmentWide`, `AugMix` | none | `.map`, a kernel, or `.python` with the torchvision transform on CPU |
| `RandomCrop`, `Pad`, `RandomPerspective`, `ElasticTransform`, `RandomIoUCrop`, `SanitizeBoundingBoxes` | none | `RandomScaleCrop` is scale-then-crop (RAFT's), not `RandomCrop`; boxes and points follow the geometry but are not clipped or dropped |
| `Lambda`, custom `nn.Module` transform | [`.map`][forebay.Pipeline.map] (batch, torch) or [`.kernel`][forebay.Pipeline.kernel] (Triton) | [Custom kernels and .map](kernels.md) |
| timm `RandAugment('rand-m9-mstd0.5-inc1')` | `forebay.RandAugment(m=9, mstd=0.5)` | same, except bilinear only (timm picks bilinear or bicubic per op) |
| timm `RandomErasing(mode='pixel')`, `Mixup` / `CutMix` | `forebay.RandomErasing(mode=forebay.EraseMode.PIXEL)`, `forebay.Mixup(...)` | same |
| timm `Resize(crop_pct)` + `CenterCrop` (eval) | `forebay.Resize(int(size / crop_pct))`, `forebay.CenterCrop(size)` | same region, up to the rounding above |
| albumentations `HorizontalFlip`, `VerticalFlip`, `Affine` / `ShiftScaleRotate`, `ColorJitter`, `ToGray`, `GaussianBlur`, `Blur`, `RandomGamma`, `GaussNoise`, `CoarseDropout`, `Normalize` | `HFlip`, `VFlip`, `RandomAffine`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, `BoxBlur`, `RandomGamma`, `RandomNoise`, `Occlude`, `Normalize` | closest, per op; `Blur` / `BoxBlur` reflect-101 as OpenCV |
| albumentations masks, bboxes, keypoints (`additional_targets`) | `.transform(targets={col: forebay.Role...})` | masks (nearest), boxes, points, depth, flow and camera matrices follow the geometry by role |
| albumentations anything else (`CLAHE`, `GridDistortion`, `MotionBlur`, `ImageCompression`, `RandomBrightnessContrast`, ...) | none | `ColorJitter(brightness=, contrast=)` is the nearest to `RandomBrightnessContrast`; the rest are a kernel or `.map` |

Ops apply in one fixed order: geometric, `RandAugment`, colour, blur, noise, `Normalize`, erasing and
occlusion. Listing them out of order is an error. A `Compose` that puts a colour op before a flip or an
affine cannot be written that way, because the geometric op runs first. The [zoo](../examples/index.md)
pipelines are checked to deliver the same batches as their canonical loaders.

## What has no forebay equivalent

- **A `Dataset` object you index in Python at run time.** `ds[i]` on a `forebay.Dataset` returns the row's
  manifest record, not decoded data. There is no `random_split` over objects, and no `ConcatDataset` of
  arbitrary classes. A dataset is a manifest built once. `.python` calls
  your code per sample, but each sample must be addressable by a row of the manifest.
- **`IterableDataset` and unbounded streams.** The plan needs the sample count and positions, so a source
  is indexed first. WebDataset shards, TFRecord files and JSONL files are indexed in place
  ([Getting data in](ingest.md)). A generator that produces samples on the fly, or a stream of unknown
  length, has no lane.
- **Custom Python samplers and `batch_sampler`.** The order comes from the plan's arguments: the shuffle
  mode, filters, weights, rules, units and windows. The plan is fixed ahead of the step, so a sampler that
  needs state from the training loop, such as online hard example mining or curriculum learning by loss,
  cannot steer it within an epoch. Between epochs it can: build each epoch's `Plan` with weights from what
  the epoch before measured ([Sampling steered by training](../concepts/sampling.md#sampling-steered-by-training)
  has a working example), or update a filter or weights over [annotations](annotations.md) between runs.
- **`drop_last`.** Use `Plan(last=forebay.Last.DROP)` or `forebay.Last.PARTIAL`. The default carries the
  last step into the next epoch ([above](#samplers-shuffling-epochs)).
- **Per-batch collate functions for built-in lanes**, `worker_init_fn`, `get_worker_info`, `timeout` and
  `multiprocessing_context`. There are no worker processes.
- **Ops not in the table.** These include `AutoAugment`, `TrivialAugment`, `AugMix`, elastic and optical
  distortions, and 3D augmentation ops. Volumes come through [`.patches`](augment.md#patches-3d) without
  them.
- **Arbitrary decoders.** The lanes decode JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC, H.264, HEVC, AV1, FLAC,
  WAV, AAC and raw tensors ([Getting data in](ingest.md#blobs-codecs-and-kinds)). Other formats are `OPAQUE` bytes for
  `.python`.
- **Sharing a loaded dataset between runs.** Pipelines share nothing in memory, so two pipelines over one
  dataset each read and decode it
  ([Choosing settings](../concepts/performance.md#several-models-or-experiments-per-gpu)).
