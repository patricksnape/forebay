# Coming from torch DataLoader

A typical `torch.utils.data` input has three parts. A `Dataset` decodes and transforms one sample in
`__getitem__`. A sampler decides the order, shuffling, rank slicing and weights. A `DataLoader` collates the
samples into batches using worker processes.

forebay keeps the same three jobs but splits them differently. The [`Dataset`][forebay.Dataset] is a
manifest of where every sample's bytes are. The [`Plan`][forebay.Plan] decides every step's items ahead of
time. The [`Pipeline`][forebay.Pipeline] decodes and augments whole batches on native threads. This page
maps each piece of the torch version to its forebay counterpart, runs both on the same toy data, and lists
what has no counterpart. A coding agent can do the conversion for you and check the result: see
[Coding agents](agents.md).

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

Pick the thread count for the machine, not the model. `forebay.tune(pipe)` sweeps the loader and IO knobs
on your machine and saves a profile ([Tuning](../concepts/tuning.md)).
[Choosing settings](../concepts/performance.md) says what to set for each setup, in particular for several
GPUs per machine.

## Resume

A plain `DataLoader` cannot resume inside an epoch. You save the model and optimizer and restart the
epoch, or use `torchdata`'s `StatefulDataLoader`, which saves worker state. A forebay plan is a function of
the step, so resuming means starting at that step:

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
