# Mapping an existing loader to forebay

Extracted from the PyTorch migration guide (https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/) by `build_references.py`, which the online page keeps current; that page also runs both versions on toy data. `help(...)` on the installed package gives exact signatures.

The data-in calls are `forebay.index.files` / `.table` / `.shards` / `.tfrecord` / `.lines`, and `forebay.ingest.from_loader` for a one-time conversion.

## Where to start, and when to stop

Time a training run with your current loader first. If the model rarely waits for a batch, a faster
loader is unlikely to shorten the run. If it does wait, try one change at a time.

1. **Keep the data where it is.** [Index the files, shards or table](https://forebay.readthedocs.io/en/latest/guides/ingest/) and retain a stable ID
   for each sample. Keep custom decoding in a `forebay.Python` source and batch
   processing in `.map`.
2. **Check what reaches the model.** Compare IDs, labels, shapes, the last batch of an epoch and the
   first batch after a restart. Check deterministic outputs directly. For random transforms, compare
   the distribution of crops or colours over many samples.
3. **Measure again with the model running.** Call [`explain()`](https://forebay.readthedocs.io/en/latest/concepts/explain/) to see how
   long the model waits. If Python processing dominates, try a native transform. If many small reads
   dominate, inspect [the plan](https://forebay.readthedocs.io/en/latest/guides/plan-view/) and try [priming](https://forebay.readthedocs.io/en/latest/concepts/priming/) a subset.

If your `Dataset` builds samples that an index cannot describe, you can
[convert the samples once](https://forebay.readthedocs.io/en/latest/guides/custom-loaders/#convert-an-existing-loader). Allow space for a copy.
Move random transforms out of `__getitem__` before conversion, or every epoch will see the same
random crop. The converter checks only the first few samples for randomness. Check later records too.

Keep your current sampler if the model chooses the next sample during an epoch. Forebay can use
[feedback from training](https://forebay.readthedocs.io/en/latest/concepts/sampling/#sampling-steered-by-training) between epochs.

## DataLoader arguments

On one GPU, use the same batch size in both loaders. With `DistributedSampler`, PyTorch takes a
batch size per rank. Forebay takes the total across ranks. For example, four ranks reading 32
images each need `global_batch_size=128`.

| `DataLoader` argument | Forebay setting |
|---|---|
| `dataset` | Pass a `Dataset` or `Pack` to `Plan`. |
| `batch_size` | Set `global_batch_size` to a multiple of `world_size`. |
| `shuffle` | Use `forebay.Shuffle.GLOBAL` (the default) or `forebay.Shuffle.NONE` for storage order. See [Shuffling and IO cost](https://forebay.readthedocs.io/en/latest/concepts/shuffle/). |
| `sampler`, `batch_sampler` | Set [sampling options](https://forebay.readthedocs.io/en/latest/concepts/sampling/) such as `where`, `weights`, `batching`, `shuffle`, `units` and `epoch_size`. |
| `drop_last` | Use `forebay.Last.DROP` for `True` or `forebay.Last.PARTIAL` for `False`. The default of a shuffled plan, `forebay.Last.WRAP`, fills the [last batch](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#samplers-shuffling-epochs) from the next epoch. |
| `collate_fn` | Choose the [batch layout](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#batches-and-collate) with the sources, pass `collate=` to `forebay.Python` or use `.map` on the batch. |
| `generator` | Set `seed` on the plan. |
| `num_workers` | Set `threads` on `forebay.tuning.Loader`. The default uses the CPU cores available to the process. |
| `prefetch_factor` | `lookahead` controls how many batches to plan and read ahead. `max_batches_out` limits how many finished batches to hold. |
| `pin_memory` | Forebay manages pinned buffers internally. |
| `persistent_workers`, `worker_init_fn`, `multiprocessing_context` | Forebay uses threads in the training process. |
| `timeout` | No equivalent. |

## Dataset and `__getitem__`

In a map-style PyTorch dataset, `__getitem__(i)` can both find a sample and decode it.
Forebay separates those jobs. The [manifest](https://forebay.readthedocs.io/en/latest/concepts/manifest/) records where to find
the bytes for row `i` and stores fields such as labels and captions. The pipeline's sources
read and decode the bytes.

| What `__getitem__` does | How to do it in Forebay |
|---|---|
| Opens and decodes an image | Index the folder with `forebay.index.files`. Read the images with `forebay.Image()`. |
| Looks up labels in a table | [Index the table](https://forebay.readthedocs.io/en/latest/guides/ingest/#a-table-of-files-and-byte-ranges) and read the columns with `forebay.Fields`. |
| Reads a pair of images or several camera views | Put the files in one row with a `forebay.index.File()` column for each view. Give each column a source. |
| Reads clips, audio or tensors | Choose the plan's units and a matching source for [video](https://forebay.readthedocs.io/en/latest/guides/video/), [audio](https://forebay.readthedocs.io/en/latest/guides/audio/), tensors or 3D patches. |
| Calls a Python library to decode bytes | Pass your function to `forebay.Python`. |
| Generates or joins samples that an index cannot describe | [Convert deterministic samples once](https://forebay.readthedocs.io/en/latest/guides/custom-loaders/#convert-an-existing-loader) with `forebay.ingest.from_loader`. |

If you already have a Python decoder, try it as a `forebay.Python` source.
Forebay reads the bytes ahead of time, passes them to your function as views in a dictionary
and collates the results. The following example uses the same decoding function in both loaders.

## Samplers, shuffling, epochs

A PyTorch sampler yields indices in sequence. A Forebay plan can tell you which samples belong
to any step without visiting earlier steps. To change the order, set the sampling options on the
plan. To iterate over a particular epoch, pass its number to `pipe.epoch(e)`.

| torch | Forebay |
|---|---|
| `shuffle=True`, a new order per epoch via `sampler.set_epoch(e)` | the default; every epoch is another permutation, a function of `(seed, epoch)`: nothing to call |
| `shuffle=False` | `Plan(shuffle=forebay.Shuffle.NONE)`: storage order every epoch |
| `DistributedSampler(num_replicas, rank)` | `Plan(world_size=size, rank=rank)`; each rank reads a contiguous `global_batch_size // world_size` slice of every global batch ([Multi-GPU](https://forebay.readthedocs.io/en/latest/guides/multi-gpu/)) |
| `Subset`, `random_split`, filtering | `Plan(where="split == 'train'")` over a column, or index separate datasets |
| a seeded `Generator` | `Plan(seed=)` |
| `len(loader)` | `plan.steps(e)`, `plan.epoch_bounds(e)`; `len(forebay.Epochs(pipe))` |
| one pass over the data | `for step, batch in pipe.epoch(e)` |
| `for images, labels in loader` | `for step, batch in pipe.epoch(e)`, then `batch["image"]`, `batch["label"]` |
| `for epoch: for batch in loader` | one `pipe.epoch(e)` per epoch; or `pipe.steps()`, which never ends |

## Transforms

Forebay's image ops run on the GPU, on the whole batch, after decode; the crop runs during decode. The
table maps the common ones. "Same" means that the op's docstring states those semantics, and that the op is
checked against the library's own functional implementation. `forebay.augment.reference` is the oracle that
the fused path must match ([Transforms](https://forebay.readthedocs.io/en/latest/guides/augment/#the-op-catalogue)). "Closest" means a comparable op
that was not compared parameter by parameter. The draws always come from Forebay, not from the library's
RNG. The parameters are in the [API reference](https://forebay.readthedocs.io/en/latest/reference/augment/).

| from | Forebay | exactness |
|---|---|---|
| torchvision `RandomResizedCrop(size, scale, ratio)` | `forebay.RandomResizedCrop(size, scale=, ratio=)` | same distribution of boxes; PIL's antialiased bilinear (or `interpolation=forebay.Interpolation.BICUBIC`, its bicubic) |
| `Resize(n)` + `CenterCrop(m)` | `forebay.Resize(n)`, `forebay.CenterCrop(m)` | same region, up to rounding: Forebay centres the crop exactly, while torchvision rounds the resized size and the crop offset to whole pixels, so the two crops can sit up to half an output pixel apart |
| `Resize((h, w))` | `forebay.Resize((h, w))` | squashes; `fit=forebay.Fit.CONTAIN` keeps the aspect with black bars |
| `RandomHorizontalFlip`, `RandomVerticalFlip` | `forebay.HFlip`, `forebay.VFlip` (an `HFlip` right after a `RandomResizedCrop` runs in the decoder) | same |
| `ColorJitter` | `forebay.ColorJitter` | same as v2 on tensors (functional arithmetic, per-sample random order); v1 on PIL images rounds each step to whole levels, about one level away |
| `RandomGrayscale` | `forebay.RandomGrayscale` | same |
| `Grayscale()` | `forebay.Grayscale()`, after the colour transforms; without colour transforms, `forebay.Image(pixels=forebay.Pixels(channels=1))` | same; `Pixels(channels=1)` rounds to whole levels as Pillow does, and reads a JPEG's stored brightness |
| `GaussianBlur` | `forebay.GaussianBlur` | same |
| `RandomAffine`, `RandomRotation` | `forebay.RandomAffine` (rotation, translation, scale, shear) | same (uniform) |
| `Normalize` | `forebay.Normalize` (`bgr=True` writes BGR) | same |
| `RandomErasing` | `forebay.RandomErasing` | same (timm's `const` / `rand` / `pixel` modes) |
| `ToTensor`, `ConvertImageDtype` | `.transform(..., dtype=torch.float32)` writes `[0, 1]`. `Normalize` writes `float32` without it; chains without `Normalize` or `dtype=` keep `uint8` (computing internally in `float32`) | |
| v2 `MixUp`, `CutMix` | `.mixup(forebay.Mixup(...))` | timm's `Mixup` semantics (Beta draws, soft `batch["target"]`), not v2's `MixUp` / `CutMix` classes; the local batch must be even |
| `RandomSolarize` | `forebay.RandomSolarize` | same; the values before it are not rounded to `uint8` |
| several transforms of one image, as DINO's multi-crop | one `forebay.Image(name=, random_group=)` of the same column per crop, each with its own `.transform(..., columns=[name])` | the image is read and decoded once |
| BEiT, iBOT and DINOv2 block masks | `.block_masks(forebay.BlockMasks(...))` | same rule; the ratio and whether to mask are drawn per image |
| `RandomAdjustSharpness`, `RandomPosterize`, `RandomEqualize`, `RandomAutocontrast` | only inside `forebay.RandAugment`'s timm op set | not standalone |
| `RandAugment` (torchvision) | `forebay.RandAugment` | timm's `rand-m9-mstd0.5-inc1`, not torchvision's op set |
| `AutoAugment`, `TrivialAugmentWide`, `AugMix` | none | `.map`, a kernel, or a `forebay.Python` source with the torchvision transform on CPU |
| `RandomCrop` | `forebay.RandomCrop` | on images of one size, without padding; `forebay.RandomScale` before it scales them |
| `RandomPerspective`, `ElasticTransform`, `RandomIoUCrop`, `SanitizeBoundingBoxes` | none | boxes and points follow the geometry but are not clipped or dropped |
| `Lambda`, custom `nn.Module` transform | `.map` (batch, torch) or `.kernel` (Triton) | [Custom kernels and .map](https://forebay.readthedocs.io/en/latest/guides/kernels/) |
| timm `RandAugment('rand-m9-mstd0.5-inc1')` | `forebay.RandAugment(m=9, mstd=0.5)` | same, except bilinear only (timm picks bilinear or bicubic per op) |
| timm `RandomErasing(mode='pixel')`, `Mixup` / `CutMix` | `forebay.RandomErasing(mode=forebay.EraseMode.PIXEL)`, `forebay.Mixup(...)` | same |
| timm `Resize(crop_pct)` + `CenterCrop` (eval) | `forebay.Resize(int(size / crop_pct))`, `forebay.CenterCrop(size)` | same region, up to the rounding above |
| albumentations `HorizontalFlip`, `VerticalFlip`, `Affine` / `ShiftScaleRotate`, `ColorJitter`, `ToGray`, `GaussianBlur`, `Blur`, `RandomGamma`, `GaussNoise`, `CoarseDropout`, `Normalize` | `HFlip`, `VFlip`, `RandomAffine`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, `BoxBlur`, `RandomGamma`, `RandomNoise`, `Occlude`, `Normalize` | closest, per op; `Blur` / `BoxBlur` reflect-101 as OpenCV |
| albumentations masks, bboxes, keypoints (`additional_targets`) | `role=` and `belongs_to=` on the source, or `.map(fn, targets={key: forebay.Target(forebay.Role..., belongs_to="image")})` | masks (nearest), boxes, points, depth, flow and camera matrices follow the geometry by role |
| albumentations anything else (`CLAHE`, `GridDistortion`, `MotionBlur`, `ImageCompression`, `RandomBrightnessContrast`, ...) | none | `ColorJitter(brightness=, contrast=)` is the nearest to `RandomBrightnessContrast`; the rest are a kernel or `.map` |

Ops apply in one fixed order: geometric, `RandAugment`, colour, blur, noise, `Normalize`, erasing and
occlusion. Listing them out of order is an error. A `Compose` that puts a colour op before a flip or an
affine cannot be written that way, because the geometric op runs first. The [zoo](https://forebay.readthedocs.io/en/latest/examples/)
pipelines are checked to deliver the same batches as their original loaders.

## What has no Forebay equivalent

- **A `Dataset` object you index in Python at run time.** `ds[i]` on a `forebay.Dataset` returns the row's
  manifest record, not decoded data. There is no `random_split` over objects, and no `ConcatDataset` of
  arbitrary classes. A dataset is a manifest built once. `forebay.Python` calls
  your code per sample, but each sample must be addressable by a row of the manifest.
- **`IterableDataset` and unbounded streams.** The plan needs the sample count and positions, so a source
  is indexed first. WebDataset shards, TFRecord files and JSONL files are indexed in place
  ([Getting data in](https://forebay.readthedocs.io/en/latest/guides/ingest/)). A generator that produces samples on the fly, or a stream of unknown
  length, has no source.
- **Custom Python samplers and `batch_sampler`.** The order comes from the plan's arguments: the shuffle
  mode, filters, weights, rules, units and windows. The plan is fixed ahead of the step, so a sampler that
  needs state from the training loop, such as online hard example mining or curriculum learning by loss,
  cannot steer it within an epoch. Between epochs it can: build each epoch's `Plan` with weights from what
  the epoch before measured ([Sampling steered by training](https://forebay.readthedocs.io/en/latest/concepts/sampling/#sampling-steered-by-training)
  has a working example), or update a filter or weights over [annotations](https://forebay.readthedocs.io/en/latest/guides/annotations/) between runs.
- **`drop_last`.** Use `Plan(last=forebay.Last.DROP)` or `forebay.Last.PARTIAL`. A shuffled plan carries the
  last step into the next epoch ([above](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#samplers-shuffling-epochs)).
- **Per-batch collate functions for built-in sources**, `worker_init_fn`, `get_worker_info`, `timeout` and
  `multiprocessing_context`. There are no worker processes.
- **Ops not in the table.** These include `AutoAugment`, `TrivialAugment`, `AugMix`, elastic and optical
  distortions, and 3D augmentation ops. Volumes come through [`forebay.Patches`](https://forebay.readthedocs.io/en/latest/guides/augment/#patches-of-volumes-3d) without
  them.
- **Arbitrary decoders.** The sources decode JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC, H.264, HEVC, AV1, VP9,
  VP8, MPEG-4 Part 2, FLAC, WAV, AAC and raw tensors ([Getting data in](https://forebay.readthedocs.io/en/latest/guides/ingest/#blobs-codecs-and-kinds)). Other formats are `OPAQUE` bytes for
  `forebay.Bytes` or `forebay.Python`.
- **Sharing a loaded dataset between runs.** Pipelines share nothing in memory, so two pipelines over one
  dataset each read and decode it
  ([Choosing settings](https://forebay.readthedocs.io/en/latest/concepts/performance/#several-models-or-experiments-per-gpu)).
