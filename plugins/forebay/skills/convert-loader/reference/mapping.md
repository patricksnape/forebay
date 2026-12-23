# Mapping an existing loader to forebay

Extracted from the PyTorch migration guide (https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/) by `build_references.py`, which the online page keeps current; that page also runs both versions on toy data. `help(...)` on the installed package gives exact signatures.

The data-in calls are `forebay.index.files` / `.table` / `.shards` / `.tfrecord` / `.lines`, and `forebay.ingest.from_loader` for a one-time conversion.

## Where to start, and when to stop

Each row is a starting point, the smallest change that tests forebay on it, and the evidence that decides the next
step. Stop when the model stays fed: a faster loader does not make a GPU-bound step faster.

| Starting point | Smallest useful change | Evidence for the next decision |
|---|---|---|
| Files, shards or a table you already have | Index them in place with `forebay.index.files`, `forebay.index.table` or `forebay.index.shards`, keeping stable source IDs. Keep custom per-sample logic in a `forebay.Python` source and batch post-processing in `.map`. | Compare IDs, labels, shapes, the last batch of an epoch and a resume with the current loader. Run [`explain()`](https://forebay.readthedocs.io/en/latest/concepts/explain/) during real training. Stop if the model already stays fed. |
| A trusted `Dataset` that builds deterministic samples | Convert it once with `forebay.ingest.from_loader` ([Bring your own loader](https://forebay.readthedocs.io/en/latest/guides/custom-loaders/#convert-an-existing-loader)). Move random augmentation out of `__getitem__` first. Budget disk for the written copy. | Compare samples by source ID. The randomness check reads only the first samples twice, so test later records as well. Do not write shuffled batches, and do not freeze a random crop into the data. |
| Expensive Python work per sample | Replace one measured bottleneck at a time with a native stage. Keep the other stages and the trainer fixed. | Compare CPU time, samples per second through the model, and the wait `explain()` reports. Deterministic outputs must be equal; random ones must match in distribution within stated tolerances. |
| Many small reads, or the same media decoded every epoch | Inspect the plan with [`plan.view`](https://forebay.readthedocs.io/en/latest/guides/plan-view/), estimate the storage, then try [priming](https://forebay.readthedocs.io/en/latest/concepts/priming/) on a representative subset. | Check the mapping back to source rows and the fidelity of the primed copy. Report changes to order or augmentation separately. Retune only after measuring the layout change by itself. |
| Samples chosen by the model within an epoch (online hard example mining, curriculum by loss) | Keep the current loader for that workload. | Revisit when the choice can be made between epochs ([Sampling steered by training](https://forebay.readthedocs.io/en/latest/concepts/sampling/#sampling-steered-by-training)). |

## DataLoader arguments

| `DataLoader(...)` | forebay | notes |
|---|---|---|
| `dataset` | `Plan(dataset)` | a `Dataset` (manifest, Lance, S3) or `Pack` |
| `batch_size` | `Plan(global_batch_size=)` | **global**: with `DistributedSampler` torch's `batch_size` is per rank, forebay's `batch` is the sum over ranks (`batch = per_gpu * world_size`; it must divide) |
| `shuffle=True` | `Plan(shuffle=forebay.Shuffle.GLOBAL)` (default) | `shuffle=False` is `forebay.Shuffle.NONE`; the others trade randomness for fewer reads ([Shuffling and IO cost](https://forebay.readthedocs.io/en/latest/concepts/shuffle/)) |
| `sampler`, `batch_sampler` | `Plan(where=, weights=, rule=, window=, units=, epoch_size=)` | declarative, not a Python object: see [Sampling and balance](https://forebay.readthedocs.io/en/latest/concepts/sampling/) |
| `num_workers` | `forebay.tuning.Loader(threads=)` | threads in your process, default one per core of this process's CPU affinity / cgroup limit |
| `prefetch_factor` | `forebay.tuning.Loader(lookahead=, max_batches_out=)` | `lookahead`: batches planned and read ahead; `max_batches_out`: finished batches held |
| `pin_memory` | (always, internally) | |
| `persistent_workers` | (nothing to persist) | sources start when iteration starts; see [epochs](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#samplers-shuffling-epochs) |
| `collate_fn` | the sources' batch layout; `.map`; `forebay.Python(collate=)` | [Batches and collate](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#batches-and-collate) |
| `drop_last` | `Plan(last=)` | `forebay.Last.DROP` is `drop_last=True`, `forebay.Last.PARTIAL` is `drop_last=False`; the default `forebay.Last.WRAP` fills the last batch from the next epoch ([Samplers, shuffling, epochs](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#samplers-shuffling-epochs)) |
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
| reads a label or metadata from a CSV / a list | `forebay.index.table(ds, rows, file_columns=...)`: columns of the manifest, usable in `where=`, weights, `forebay.Fields(...)` ([Getting data in](https://forebay.readthedocs.io/en/latest/guides/ingest/)) |
| reads several files per sample (a pair, a camera rig) | one `forebay.index.table` row with several `forebay.index.File()` columns; one source per column |
| builds samples in ways no index describes (generated, joined from several sources, decoded by a library) | `forebay.ingest.from_loader` writes every sample once into a forebay dataset, after checking that the samples are deterministic ([Bring your own loader](https://forebay.readthedocs.io/en/latest/guides/custom-loaders/#convert-an-existing-loader)) |
| reads video clips, audio, tensors, 3D patches | the plan's units and the matching source ([Video](https://forebay.readthedocs.io/en/latest/guides/video/), [Audio](https://forebay.readthedocs.io/en/latest/guides/audio/), `forebay.Tensor`, `forebay.Boxes`) |
| calls a library on bytes or anything else | `forebay.Python(fn)`: `fn(sample)` per sample on forebay's threads |

`forebay.Python` keeps your function and moves everything around it into forebay. forebay plans the step,
including the shuffle, ranks, weights and resume. It reads each row's bytes ahead with ranged, coalesced IO,
hands `fn` a dict with the bytes as zero-copy views, and collates the results. Here is a torch `Dataset`
over the toy files, and the same function as a `forebay.Python` source:

## Samplers, shuffling, epochs

A torch sampler is an iterator of indices, advanced by `set_epoch` and sliced by `DistributedSampler`. A
forebay plan is a pure function: the items of step `s` depend only on the plan's arguments and on `s`. The
correspondence is:

| torch | forebay |
|---|---|
| `shuffle=True`, a new order per epoch via `sampler.set_epoch(e)` | the default; every epoch is another permutation, a function of `(seed, epoch)`: nothing to call |
| `shuffle=False` | `Plan(shuffle=forebay.Shuffle.NONE)`: storage order every epoch |
| `DistributedSampler(num_replicas, rank)` | `Plan(world_size=size, rank=rank)`; each rank reads a contiguous `global_batch_size // world_size` slice of every global batch ([Multi-GPU](https://forebay.readthedocs.io/en/latest/guides/multi-gpu/)) |
| `Subset`, `random_split`, filtering | `Plan(where="split == 'train'")` over a column, or index separate datasets |
| a seeded `Generator` | `Plan(seed=)` |
| `len(loader)` | `plan.steps(e)`, `plan.epoch_bounds(e)`; `len(forebay.Epochs(pipe))` |
| one pass over the data | `for step, batch in pipe.epoch(e)` |
| `for images, labels in loader` | `for step, batch in pipe.epoch(e)`, then `batch["image"]`, `batch["label"]` |
| `for epoch: for batch in loader` | `for step, batch in pipe` runs forever; or one `pipe.epoch(e)` per epoch |

## Transforms

forebay's image ops run on the GPU, on the whole batch, after decode; the crop runs during decode. The
table maps the common ones. "Same" means that the op's docstring states those semantics, and that the op is
checked against the library's own functional implementation. `forebay.augment.reference` is the oracle that
the fused path must match ([Transforms](https://forebay.readthedocs.io/en/latest/guides/augment/#the-op-catalogue)). "Closest" means a comparable op
that was not compared parameter by parameter. The draws always come from forebay, not from the library's
RNG. The parameters are in the [API reference](https://forebay.readthedocs.io/en/latest/reference/augment/).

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
| v2 `MixUp`, `CutMix` | `.mixup(forebay.Mixup(...))` | timm's `Mixup` semantics (Beta draws, soft `batch["target"]`), not v2's `MixUp` / `CutMix` classes; the local batch must be even |
| `RandomAdjustSharpness`, `RandomPosterize`, `RandomSolarize`, `RandomEqualize`, `RandomAutocontrast` | only inside `forebay.RandAugment`'s timm op set | not standalone |
| `RandAugment` (torchvision) | `forebay.RandAugment` | timm's `rand-m9-mstd0.5-inc1`, not torchvision's op set |
| `AutoAugment`, `TrivialAugmentWide`, `AugMix` | none | `.map`, a kernel, or a `forebay.Python` source with the torchvision transform on CPU |
| `RandomCrop`, `Pad`, `RandomPerspective`, `ElasticTransform`, `RandomIoUCrop`, `SanitizeBoundingBoxes` | none | `RandomScaleCrop` is scale-then-crop (RAFT's), not `RandomCrop`; boxes and points follow the geometry but are not clipped or dropped |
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
pipelines are checked to deliver the same batches as their canonical loaders.

## What has no forebay equivalent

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
- **`drop_last`.** Use `Plan(last=forebay.Last.DROP)` or `forebay.Last.PARTIAL`. The default carries the
  last step into the next epoch ([above](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/#samplers-shuffling-epochs)).
- **Per-batch collate functions for built-in sources**, `worker_init_fn`, `get_worker_info`, `timeout` and
  `multiprocessing_context`. There are no worker processes.
- **Ops not in the table.** These include `AutoAugment`, `TrivialAugment`, `AugMix`, elastic and optical
  distortions, and 3D augmentation ops. Volumes come through [`forebay.Boxes`](https://forebay.readthedocs.io/en/latest/guides/augment/#boxes-of-volumes-3d) without
  them.
- **Arbitrary decoders.** The sources decode JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC, H.264, HEVC, AV1, VP9,
  VP8, MPEG-4 Part 2, FLAC, WAV, AAC and raw tensors ([Getting data in](https://forebay.readthedocs.io/en/latest/guides/ingest/#blobs-codecs-and-kinds)). Other formats are `OPAQUE` bytes for
  `forebay.Bytes` or `forebay.Python`.
- **Sharing a loaded dataset between runs.** Pipelines share nothing in memory, so two pipelines over one
  dataset each read and decode it
  ([Choosing settings](https://forebay.readthedocs.io/en/latest/concepts/performance/#several-models-or-experiments-per-gpu)).
