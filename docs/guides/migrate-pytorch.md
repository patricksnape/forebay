# Coming from torch DataLoader

A typical `torch.utils.data` input is a `Dataset` (`__getitem__` decodes and transforms one sample), a
sampler (order, shuffling, rank slicing, weights), and a `DataLoader` that collates the samples into batches
using worker processes. forebay keeps the same three jobs and splits them differently: the
[`Dataset`][forebay.Dataset] is a manifest of where every sample's bytes are, the [`Plan`][forebay.Plan]
decides every step's items ahead of time, and the [`Pipeline`][forebay.Pipeline] decodes and augments whole
batches on native threads. This page maps each piece of the torch version to its forebay counterpart, runs
both on the same toy data, and lists what has no counterpart.

| torch | forebay |
|---|---|
| `Dataset` with `__getitem__` over files | [`index_files` / `index_table`](ingest.md) (a manifest, nothing copied); per-sample Python: [`Pipeline.python`][forebay.Pipeline.python] |
| `sampler`, `shuffle=`, `DistributedSampler`, `set_epoch` | [`Plan(shuffle=, rank=, seed=)`][forebay.Plan] |
| `WeightedRandomSampler`, class re-sampling | `Plan(weights=forebay.Balance(...) / forebay.RepeatFactor(...) / forebay.Weight(...), where=)` ([Sampling](../concepts/sampling.md)) |
| `batch_size`, `collate_fn` | `Plan(batch=)` (global); the batch is a dict; [`.map`][forebay.Pipeline.map] |
| `num_workers`, `prefetch_factor`, `pin_memory`, `persistent_workers` | native threads: [`forebay.tuning.Loader(threads=, lookahead=, max_batches_out=, prefetch=)`][forebay.tuning.Loader] in a [`forebay.Tuning`][forebay.Tuning] |
| `transforms` (torchvision v2, timm, albumentations) | the image lane and [`.augment`][forebay.Pipeline.augment] ([table below](#transforms)) |
| mid-epoch resume | `pipe.state_dict()` / `load_state_dict()` |

## The same recipe twice

The recipe is torchvision's: an `ImageFolder`, `RandomResizedCrop`, a flip, `ColorJitter`, `Normalize`. The
toy data is the `data/images/<class>/NNN.jpg` folder of [your first pipeline](../getting-started/first-pipeline.md)
(4 classes of 64 images). First torch, with every `DataLoader` knob a training script usually sets:

```python
--8<-- "snippets/migrate_pytorch_torch.py"
```

```text
256 samples, 4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.06 std 1.18 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.25 std 1.22 labels [64, 64, 64, 64]
```

Then forebay. `data/ds` is the same folder indexed in place by
`index_files("data/ds", "data/images/**/*.jpg", label="parent")`, which is what `ImageFolder` does with the
directory names:

```python
--8<-- "snippets/migrate_pytorch_forebay.py"
```

```text
4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.19 std 1.18 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.15 std 1.22 labels [64, 64, 64, 64]
batch keys: ['crop', 'epoch', 'failures', 'image', 'label', 'position', 'row', 'skipped']
```

What corresponds to what:

- `RandomResizedCrop(64)` + `RandomHorizontalFlip()` is `.image(size=64)`: the default crop mode is
  `RANDOM_RESIZED` with a flip, done during decode (the decode threads decode only the crop's region).
  `ColorJitter` and `Normalize` are one fused pass on the batch ([Augmentation](augment.md)). `ToTensor` is
  implicit: the result is `float32` in `[0, 1]` before `Normalize`.
- The statistics match (the means and standard deviations are of random augmentations, so they are close, not
  equal); the draws do not: torch seeds every worker's RNG separately, forebay draws each sample's crop and
  jitter from `(seed, the sample's position in the stream)`. A seed gives the same augmented batches in every
  run, on any machine and thread count, but not the batches torch would give for that seed.
- There is no epoch loop: `len(pipe)` is the steps of epoch 0, and `pipe.epoch(e)` iterates one epoch's
  steps. `drop_last` is the plan's `last=` ([below](#samplers-shuffling-epochs)).
- A batch is a `dict`, not a tuple: `batch["image"]`, `batch["label"]` (both on the device already, ready on
  your current CUDA stream), plus `row` (the dataset row of each sample, the key back to your own data),
  `position`, and the failure counters ([What a batch contains](../concepts/model.md#what-a-batch-contains)).
- No `.cuda(non_blocking=True)`: the batch is made on the GPU. `pin_memory` has no counterpart because there is
  no host batch to pin; the lanes stage into their own pinned buffers.

## DataLoader arguments

| `DataLoader(...)` | forebay | notes |
|---|---|---|
| `dataset` | `Plan(source)` | a [`Dataset`][forebay.Dataset] (manifest, Lance, S3) or [`Pack`][forebay.Pack] |
| `batch_size` | `Plan(batch=)` | **global**: with `DistributedSampler` torch's `batch_size` is per rank, forebay's `batch` is the sum over ranks (`batch = per_gpu * world_size`; it must divide) |
| `shuffle=True` | `Plan(shuffle=forebay.Shuffle.GLOBAL)` (default) | `shuffle=False` is `forebay.Shuffle.NONE`; the others trade randomness for fewer reads ([Shuffling and IO cost](../concepts/shuffle.md)) |
| `sampler`, `batch_sampler` | `Plan(where=, weights=, rule=, window=, units=, epoch_size=)` | declarative, not a Python object: see [Sampling and balance](../concepts/sampling.md) |
| `num_workers` | `forebay.tuning.Loader(threads=)` | threads in your process, default one per core of this process's CPU affinity / cgroup limit |
| `prefetch_factor` | `forebay.tuning.Loader(lookahead=, max_batches_out=)` | `lookahead`: batches planned and read ahead; `max_batches_out`: finished batches held |
| `pin_memory` | (always, internally) | |
| `persistent_workers` | (nothing to persist) | lanes start when iteration starts; see [epochs](#samplers-shuffling-epochs) |
| `collate_fn` | the lane's batch layout; `.map`; `.python(collate=)` | [below](#batches-and-collate) |
| `drop_last` | `Plan(last=)` | `forebay.Last.DROP` is `drop_last=True`, `forebay.Last.PARTIAL` is `drop_last=False`; the default `forebay.Last.WRAP` fills the last batch from the next epoch ([below](#samplers-shuffling-epochs)) |
| `generator`, `worker_init_fn`, `multiprocessing_context` | `Plan(seed=)` | no processes; no worker state to seed |
| `timeout` | none | |

## Dataset and `__getitem__`

A map-style `Dataset` is a Python object that knows how to build sample `i`. forebay has no such object: a
dataset is a *manifest* of where each sample's bytes are (file, offset, length) and its scalar columns (labels,
sizes, captions, attributes), and the lanes read and decode those bytes. What replaces `__getitem__` depends on
what it did:

| `__getitem__` does | in forebay |
|---|---|
| opens a file, decodes an image, crops, resizes | `index_files` once, then `.image(...)` (the lane decodes, on native threads) |
| reads a label or metadata from a CSV / a list | `index_table(rows=...)`: columns of the manifest, usable in `where=`, weights, `.fields(...)` ([Getting data in](ingest.md)) |
| reads several files per sample (a pair, a camera rig) | one `index_table` row with several `File()` columns; one lane per column |
| reads video clips, audio, tensors, 3D patches | the matching lane ([Video](video.md), [Audio](audio.md), `.tensor`, `.patches`) |
| calls a library on bytes or anything else | [`Pipeline.python(fn)`][forebay.Pipeline.python]: `fn(sample)` per sample on forebay's threads |

`.python` keeps your function and moves everything around it: forebay plans the step (shuffle, ranks, weights,
resume), reads each row's bytes ahead with ranged, coalesced IO, hands `fn` a dict with the bytes as zero-copy
views, and collates the returns. Here is a torch `Dataset` over the toy files and the same function as a
`.python` stage:

```python
--8<-- "snippets/migrate_pytorch_dataset.py"
```

```text
torch  : {'img': ((32, 32, 32, 3), 'torch.uint8'), 'label': ((32,), 'torch.int64')}
forebay: {'img': ((32, 32, 32, 3), 'torch.uint8', 'cuda'), 'label': ((32,), 'torch.int64', 'cuda')}
```

Differences to know:

- The function receives bytes you did not open: `sample["image"]` is a read-only view of forebay's read buffer
  (`bytes(x)` to keep it), and `sample["rng"]` is a NumPy generator seeded per sample, deterministic for any
  thread count, rank layout or resume (use it instead of the global RNG; there is no `worker_init_fn`).
- It runs in threads, not processes, so pure-Python work serialises on the GIL; libraries that release it
  (PIL decoding, OpenCV, NumPy) scale with `forebay.tuning.Python(threads=)`. `explain()` says when the function's threads are the
  limit. The built-in lanes have no such limit, which is where the speed-ups in the [zoo](../examples/index.md)
  come from; `.python` is the escape hatch, not the fast path
  ([Custom kernels and .map](kernels.md#which-to-use)).
- The returned batch stays on the host unless `device=` is given.
- Dataset columns named with `.fields(...)` are keys of the sample dict, and the collated batch holds them as
  arrays (categories `int64`, numbers `float32`, as the built-in lanes deliver them).

To keep using an existing `Dataset` class that cannot be turned into a manifest (a database cursor, an
in-memory structure), index its sample ids as a table and look the sample up inside `.python(fn)` by
`sample["row"]`; the plan, ranks and resume then work on the ids.

## Samplers, shuffling, epochs

A torch sampler is an iterator of indices, advanced by `set_epoch` and sliced by `DistributedSampler`. A
forebay plan is a pure function: the items of step `s` depend on the plan's arguments and `s` only. That
gives:

| torch | forebay |
|---|---|
| `shuffle=True`, a new order per epoch via `sampler.set_epoch(e)` | the default; every epoch is another permutation, a function of `(seed, epoch)`: nothing to call |
| `shuffle=False` | `Plan(shuffle=forebay.Shuffle.NONE)`: storage order every epoch |
| `DistributedSampler(num_replicas, rank)` | `Plan(rank=(size, rank))`; each rank reads a contiguous `batch // size` slice of every global batch ([Multi-GPU](multi-gpu.md)) |
| `Subset`, `random_split`, filtering | `Plan(where="split == 'train'")` over a column, or index separate datasets |
| a seeded `Generator` | `Plan(seed=)` |
| `len(loader)` | `len(pipe)` (epoch 0); `pipe.steps_per_epoch(e)`, `pipe.epoch_bounds(e)` |
| one pass over the data | `for step, batch in pipe.epoch(e)` |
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

(The snippet only plans: [`plan_view`][forebay.Pipeline.plan_view] shows what a pipeline will read without a
GPU or any IO, which is also how to compare shuffles before training: [Querying the plan](plan-view.md).)

**`DistributedSampler`.** Torch hands rank `r` the indices `r, r + n, r + 2n, ...` and pads the epoch with repeated
samples (unless `drop_last`) so every rank has the same count. forebay's ranks read slices of one global
batch, so the sequence of global batches is the same for 1, 2 or 8 GPUs and the run can resume on a different
number of GPUs. Nothing is padded: the stream is continuous and every rank runs the same number of steps.
The global batch must divide by the world size (`ValueError` otherwise).

**`drop_last`.** The plan's `last=` says what an epoch's last step holds when the epoch is not a multiple of
the batch. The default, `forebay.Last.WRAP`, has no counterpart in torch: the step carries on into the next epoch
(above: 56 items of epoch 0 and 44 of epoch 1), so every step is full and every sample is used once per
epoch. `forebay.Last.DROP` is `drop_last=True`, and `forebay.Last.PARTIAL` is `drop_last=False`: a smaller last batch,
so one pass over an evaluation set is every item exactly once. Unlike `DistributedSampler`, `PARTIAL` does not
pad the ranks to equal counts: the last step's items go to the first ranks, and the others get fewer or
none.

**Epoch loops.** `for step, batch in pipe` is one iteration that never ends, so lanes are started once; validation
is run when `step` reaches an epoch bound. `pipe.epoch(e)` is a fresh iteration of exactly that epoch's steps
(lane start-up is paid again; `explain()` prints the time to the first batch). Each iteration starts at the
pipeline's resume point, step 0 unless you loaded a state.

### `WeightedRandomSampler`

`WeightedRandomSampler(weights, num_samples, replacement=True)` draws i.i.d. from a weight per sample. A plan
holds the *expected uses per epoch* of each row and spreads them over the epoch; weights come from a term over
attributes instead of a per-sample list:

```python
--8<-- "snippets/migrate_pytorch_weighted.py"
```

```text
WeightedRandomSampler   [97, 107, 101, 95]
Balance('kind')          [100, 100, 100, 100]
Balance('kind', 0.5)     [174, 112, 79, 35]
RepeatFactor('kind',0.2) [240, 100, 64, 28]
```

The class counts of one epoch of 400 samples (cat 240, dog 100, fox 50, owl 10). `forebay.Balance("kind")` is
`1 / count` weighting: every class equally often, here exactly 100 each (torch's i.i.d. draws scatter around
100); `alpha` interpolates toward as-stored; `forebay.RepeatFactor` is detectron2's LVIS repeat-factor sampling;
`forebay.Weight("quality")` uses a numeric column as the weight; terms multiply. `epoch_size=` sets the number
of uses (torch's `num_samples`) when weights are given. Rarely-drawn rows are re-read: over a remote store
use a window plan so repeats come from a resident pool ([Sampling and balance](../concepts/sampling.md)).

## Batches and collate

`collate_fn` stacks samples into a batch; a forebay lane makes the batch directly, so there is nothing to
collate for built-in lanes: `batch["image"]` is `uint8 [B, 3, H, W]` (or the `.augment` output),
`batch["label"]` is `int64 [B]`, and the dataset columns you ask for with
[`Pipeline.fields`][forebay.Pipeline.fields] come along. Variable-size samples are made fixed-size by the lane
(a crop and resize, `letterbox=True`, aspect `buckets=`, detection canvases `crop=forebay.Crop.SHORT_EDGE`; see
[Images](images.md)), or batched by a budget (`forebay.Budget`, audio). Where torch code post-processes a batch,
use `.map(fn)`: `fn(batch) -> batch` on the batch dict, with GPU work overlapped on a side stream. A
`.python` lane takes `collate=` for a custom collate of your function's returns.

!!! warning "torchvision v2 transforms on a batch"
    A torchvision v2 transform called on a batched tensor draws **one** set of random parameters for the whole
    batch. Applying `RandomResizedCrop`, `ColorJitter` or a flip in a `.map` therefore gives every sample the same
    crop and the same jitter. forebay's ops draw per sample; use them, or a
    [custom kernel](kernels.md) for what is missing.

## Workers, prefetch, determinism

There are no worker processes: native threads read and decode, a planner runs `lookahead` batches ahead, and
a pool of `max_batches_out` finished batches is handed to your CUDA stream through a ready event. No pickling,
no shared memory segments, no worker start-up per epoch. The mapping of the knobs and what
a saved [`forebay.Tuning`](../concepts/tuning.md) adds is in [Threads, lookahead and the
hand-over](../concepts/model.md#threads-lookahead-and-the-hand-over).

The batches do not depend on any of them. Torch seeds each worker's RNG from a base seed and the worker id,
so a random transform's draws depend on `num_workers`, and a resumed or reshuffled loader repeats nothing.
In forebay every draw is a function of `(seed, the sample's stream position, op)`:

```python
--8<-- "snippets/migrate_pytorch_workers.py"
```

```text
threads=2 lookahead=2 vs threads=8 lookahead=8: True
Tuning(loader.threads=4, loader.lookahead=6, image.staging_buffers=8)
```

Pick `threads` for the machine, not the model: `forebay.tune(pipe)` sweeps the loader and IO knobs on yours and
saves a profile ([Tuning](../concepts/tuning.md)); [Choosing settings](../concepts/performance.md) says what
to set per setup (several GPUs per machine in particular).

## Resume

A plain `DataLoader` cannot resume inside an epoch: you save the model and optimizer and restart the epoch
(or use `torchdata`'s `StatefulDataLoader`, which saves worker state). A forebay plan is a function of the
step, so resuming is starting there:

```python
torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, "ckpt.pt")
# later, on any number of GPUs:
pipe.load_state_dict(torch.load("ckpt.pt")["data"])
```

`state_dict()` is a plain dict: the next step, the position in this rank's stream, the data-parallel layout,
and a fingerprint of the plan that `load_state_dict` checks; the augmentation draws are keyed to the stream position, so the resumed run sees the same batches as the
uninterrupted one ([Exact resume](../concepts/model.md#exact-resume)). Save it when you checkpoint, not when
you iterate: every iteration starts at the resume point.

## Transforms

forebay's image ops run on the GPU on the whole batch after (or, for the crop, during) decode. The table
maps the common ones. "Same" means the op's docstring states those semantics and it is checked against the
library's own functional implementation (`forebay.augment.reference`, the oracle the fused path must match,
[Augmentation](augment.md#the-op-catalogue)); "closest" means a comparable op that was not compared parameter
by parameter; the draws are always forebay's, not the library's RNG. Parameters are in the
[API reference](../reference/augment.md).

| from | forebay | exactness |
|---|---|---|
| torchvision `RandomResizedCrop(size, scale, ratio)` | `.image(size=, scale=, ratio=)` (default `crop=forebay.Crop.RANDOM_RESIZED`) | same distribution of boxes; forebay's footprint-averaged bilinear resample (or `interpolation=forebay.Interpolation.BICUBIC`, PIL's antialiased bicubic) |
| `Resize(n)` + `CenterCrop(m)` | `.image(size=m, crop=forebay.Crop.CENTER, crop_resize=n)` | same; the default `crop_resize` is `size * 8 / 7` (timm's `crop_pct` 0.875) |
| `Resize((h, w))` | `.image(size=(h, w), crop=forebay.Crop.NONE)` | squashes; `letterbox=True` keeps the aspect with black bars |
| `RandomHorizontalFlip`, `RandomVerticalFlip` | `forebay.HFlip`, `forebay.VFlip` (the image lane's `flip=True` is the horizontal flip of `RANDOM_RESIZED`) | same |
| `ColorJitter` | `forebay.ColorJitter` | same (v2 functional arithmetic, per-sample random order) |
| `RandomGrayscale` | `forebay.RandomGrayscale` | same |
| `GaussianBlur` | `forebay.GaussianBlur` | same |
| `RandomAffine`, `RandomRotation` | `forebay.RandomAffine` (rotation, translation, scale, shear) | same (uniform) |
| `Normalize` | `forebay.Normalize` (`bgr=True` writes BGR) | same |
| `RandomErasing` | `forebay.RandomErasing` | same (timm's `const` / `rand` / `pixel` modes) |
| `ToTensor`, `ConvertImageDtype` | automatic: `.augment` writes `float32` in `[0, 1]` (or the `Normalize` range); `dtype=torch.bfloat16` | |
| v2 `MixUp`, `CutMix` | [`.mixup(forebay.Mixup(...))`][forebay.Pipeline.mixup] | timm's `Mixup` semantics (Beta draws, soft `batch["target"]`), not v2's `MixUp` / `CutMix` classes; the local batch must be even |
| `RandomAdjustSharpness`, `RandomPosterize`, `RandomSolarize`, `RandomEqualize`, `RandomAutocontrast` | only inside `forebay.RandAugment`'s timm op set | not standalone |
| `RandAugment` (torchvision) | `forebay.RandAugment` | timm's `rand-m9-mstd0.5-inc1`, not torchvision's op set |
| `AutoAugment`, `TrivialAugmentWide`, `AugMix` | none | `.map`, a kernel, or `.python` with the torchvision transform on CPU |
| `RandomCrop`, `Pad`, `RandomPerspective`, `ElasticTransform`, `RandomIoUCrop`, `SanitizeBoundingBoxes` | none | `RandomScaleCrop` is scale-then-crop (RAFT's), not `RandomCrop`; boxes and points follow the geometry but are not clipped or dropped |
| `Lambda`, custom `nn.Module` transform | [`.map`][forebay.Pipeline.map] (batch, torch) or [`.kernel`][forebay.Pipeline.kernel] (Triton) | [Custom kernels and .map](kernels.md) |
| timm `RandAugment('rand-m9-mstd0.5-inc1')` | `forebay.RandAugment(m=9, mstd=0.5)` | same, except bilinear only (timm picks bilinear or bicubic per op) |
| timm `RandomErasing(mode='pixel')`, `Mixup` / `CutMix` | `forebay.RandomErasing(mode=forebay.EraseMode.PIXEL)`, `forebay.Mixup(...)` | same |
| timm `Resize(crop_pct)` + `CenterCrop` (eval) | `crop=forebay.Crop.CENTER` | same |
| albumentations `HorizontalFlip`, `VerticalFlip`, `Affine` / `ShiftScaleRotate`, `ColorJitter`, `ToGray`, `GaussianBlur`, `Blur`, `RandomGamma`, `GaussNoise`, `CoarseDropout`, `Normalize` | `HFlip`, `VFlip`, `RandomAffine`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, `BoxBlur`, `RandomGamma`, `RandomNoise`, `Occlude`, `Normalize` | closest, per op; `Blur` / `BoxBlur` reflect-101 as OpenCV |
| albumentations masks, bboxes, keypoints (`additional_targets`) | `Pipeline.geometric` / `.augment(targets={col: forebay.Role...})` | masks (nearest), boxes, points, depth, flow and camera matrices follow the geometry by role |
| albumentations anything else (`CLAHE`, `GridDistortion`, `MotionBlur`, `ImageCompression`, `RandomBrightnessContrast`, ...) | none | `ColorJitter(brightness=, contrast=)` is the nearest to `RandomBrightnessContrast`; the rest are a kernel or `.map` |

Ops apply in one fixed order (geometric, `RandAugment`, colour, blur, noise, `Normalize`, erasing,
occlusion); listing them out of order is an error. A `Compose` that puts a colour op before a flip or an affine
cannot be written that way: the geometric op runs first. The [zoo](../examples/index.md) pipelines are checked
to deliver the same batches as their canonical loaders.

## What has no forebay equivalent

- **A `Dataset` object you index in Python at run time.** There is no `ds[i]`, no `random_split` over objects,
  no `ConcatDataset` of arbitrary classes. A dataset is a manifest built once; `.python` calls your code per
  sample, but a sample must be addressable by a row of the manifest.
- **`IterableDataset` and unbounded streams.** The plan needs the sample count and positions, so a source is
  indexed first (WebDataset shards, TFRecord and JSONL files are indexed in place, [Getting data
  in](ingest.md)). A generator that produces samples on the fly, or a stream of unknown length, has no lane.
- **Custom Python samplers and `batch_sampler`.** The order comes from the plan's arguments (shuffle mode,
  `where`, weights, rules, units, windows). A sampler that needs state from the training loop (online hard
  example mining, curriculum learning by loss) cannot steer it; the plan is fixed ahead of the step. The lever
  is `where=` or `weights=` over [annotations](annotations.md) you update between runs, in a new `Plan`.
- **`drop_last`.** `Plan(last=forebay.Last.DROP)` or `forebay.Last.PARTIAL`; the default carries the last step into
  the next epoch ([above](#samplers-shuffling-epochs)).
- **Per-batch collate functions for built-in lanes**, `worker_init_fn`, `get_worker_info`, `timeout`,
  `multiprocessing_context`: there are no worker processes.
- **Ops not in the table.** `AutoAugment`, `TrivialAugment`, `AugMix`, elastic and optical distortions, 3D
  augmentation ops (volumes come through [`.patches`](augment.md#patches-3d) without them).
- **Arbitrary decoders.** The lanes decode JPEG, PNG, WebP, AVIF, FBZC, H.264, HEVC, AV1, FLAC, WAV, AAC and raw
  tensors ([Getting data in](ingest.md#blobs-codecs-and-kinds)); other formats are `OPAQUE` bytes for `.python`.
- **Sharing a loaded dataset between runs.** Pipelines share nothing in memory: two pipelines over one dataset
  each read and decode it ([Choosing settings](../concepts/performance.md#several-models-or-experiments-per-gpu)).
