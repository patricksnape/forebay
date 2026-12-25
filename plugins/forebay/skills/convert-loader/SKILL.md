---
name: convert-loader
description: Convert an existing data loader (torch Dataset/DataLoader, torchvision, timm, albumentations, WebDataset, Hugging Face, FFCV, DALI, Lhotse, mmaction, detectron2, ultralytics or custom code) into a forebay pipeline and prove the two deliver the same data. Use when asked to port, migrate or replace an input pipeline with forebay, to write a forebay loader that reproduces a reference loader, or to check that a forebay pipeline matches the loader it replaced.
when_to_use: The user names an existing loader, dataset class or training script and wants forebay to load the same data. For making an existing forebay pipeline faster, use the optimize-loader skill instead.
---

# Convert a loader to forebay

The job is done when there are three things: a forebay pipeline that loads what the original loader loads, a
check script that proves it (rows, labels and targets exactly; pixels within a stated tolerance; random draws
by distribution), and a short report with both loaders' rates measured the same way. A conversion without the
check is not done: forebay draws its own randomness and decodes on its own threads, so "it runs" says
little about whether the batches are right.

forebay splits a torch loader's three jobs differently. The **dataset** is a manifest of where each sample's
bytes are (built once, nothing copied). The **plan** fixes every step's items ahead of time from a seed. The
**pipeline** reads, decodes and augments whole batches on native threads and hands them to your device.

## 0. Check the environment

```bash
python -c "import forebay; print(forebay.__version__); print(forebay.capabilities())"
```

`capabilities()` lists the GPUs, the decoders each one has (`jpeg: CPU, GPU`, `video: NVDEC, HYBRID`) and the
optional packages (torch, jax, pyarrow, triton, the ffmpeg program). If forebay is missing:
`pip install --pre "forebay[cu13]"` (or `cu12`, or plain `forebay` for CPU only). Python 3.12 or later.

## 1. Inventory the original loader

Read the code before writing any. Fill this table from the source, quoting `file:line` for each entry. Do not
guess parameters from names: `RandomResizedCrop(224)` has a default `scale` and `ratio`, timm's
`create_transform` expands to many ops, and a dataset class may filter or relabel rows.

| Item | What to record |
|---|---|
| Source | Where the bytes live (folders, a CSV/Parquet table, tar shards, TFRecord, Lance, S3), the format of each media column, and how a sample maps to files |
| Labels and targets | Where labels come from (parent folder, a column, a JSON), how classes are numbered, boxes/masks/points and their coordinate frame |
| Selection | Splits, filters, subsets, deduplication |
| Order and weights | `shuffle`, sampler class (weighted, repeat-factor, balanced, distributed), `drop_last`, epoch length |
| Batch | `batch_size` **per rank**, world size, collate output (tuple or dict, dtypes, layout, padding) |
| Transforms | Every op in order, with all parameters and defaults; which run on CPU, which on GPU; which are random |
| Workers and devices | `num_workers`, `pin_memory`, where tensors move to the GPU |
| Determinism | Seeds, `set_epoch`, resume behaviour |

Then decide whether forebay fits (step 7). Say so early if it does not.

## 2. Get the data in

Start with an index that copies nothing. It takes seconds:

| The data | Call |
|---|---|
| Files in folders, labelled by the class folder (`ImageFolder` layout) | `forebay.index.files("ds", "root/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER)`; other layouts (session, camera, frame in the path): `forebay.index.Template("{class}/{session}/{_}", label="class")` |
| A table (CSV, Parquet, JSONL, a list of dicts) of files, byte ranges or attributes; several files per sample | `forebay.index.table(...)` with `forebay.index.File(...)` columns |
| WebDataset `.tar` (or stored `.zip`) shards | `forebay.index.shards(...)` |
| TFRecord, JSONL or text lines | `forebay.index.tfrecord(...)`, `forebay.index.lines(...)` |
| A Lance dataset | `forebay.index.lance(...)` |
| A folder of videos, no index step at all | `forebay.Dataset("videos/", kind=forebay.SourceKind.FOLDER)` |

**The crop check (step 5) needs image sizes.** `forebay.index.files` and `index.table` read `width` and `height`
from local JPEG, PNG and AVIF headers, and batches then report each sample's crop box and flip
(`batch["crop"]`, `batch["flip"]`). For remote files or WebP (and forebay releases before 0.1.0), `batch["crop"]`
is NaN: index with `forebay.index.table` and give `width` and `height` per row yourself.

`forebay.ingest.images`, `video`, `parquet`, `tensors` and `volumes` write a new dataset, a copy. They are for
many small objects on an object store, or for re-encoding. Every function accepts `s3://` locations. Read `help(forebay.index.table)` for the exact arguments before calling it.

Check the result: `forebay.Dataset("ds")` opens it, and `forebay.attributes(ds)` holds its columns.
String columns become `int64` category codes numbered by **sorted** value, so `attrs.names["label"]` must
equal the original class list; `ImageFolder`'s classes are sorted folder names too, so they agree.

## 3. Write the plan

```python
plan = forebay.Plan(forebay.Dataset("ds"), global_batch_size=GLOBAL_BATCH, seed=0, world_size=world_size, rank=rank)
```

- **`batch` is global**: the sum over ranks. torch's `batch_size` under `DistributedSampler` is per rank, so
  `batch = batch_size * world_size`, and it must divide by the world size.
- `shuffle=True` is the default (`forebay.Shuffle.GLOBAL`); `shuffle=False` is `forebay.Shuffle.NONE`.
- `drop_last=True` is `last=forebay.Last.DROP`; `drop_last=False` is `forebay.Last.PARTIAL`. The default,
  `forebay.Last.WRAP`, fills the last step from the next epoch and has no torch equivalent. Use `PARTIAL`
  for evaluation, so one pass covers every item once.
- Filters and splits are `where="split == 'train'"` over a column, or separate datasets.
- Weighted sampling is `weights=forebay.Balance("label")`, `forebay.RepeatFactor(...)` (LVIS) or
  `forebay.Weight("column")`; terms multiply. Weights are expected uses per row per epoch, not i.i.d. draws,
  so class counts come out exact rather than scattered; `epoch_size=` plays `num_samples`.
- A sampler with its own order: `order=forebay.Order(seq)` or `forebay.Order(fn)`, where `fn(epoch, rng,
  attrs)` must depend only on its arguments.

## 4. Write the pipeline

```python
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))  # decode, and read a column
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip(),       # in the decoder
               forebay.ColorJitter(0.4, 0.4, 0.4), forebay.Normalize(MEAN, STD))  # one fused GPU pass
    .to_torch("cuda:0")
)
for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]  # already on cuda:0, float32 [B,3,H,W] / int64 [B]
```

What one sample is belongs to the plan: `Plan(units=forebay.Rows())` (the default), `forebay.Clips(...)` (video
clips), `forebay.Spans(...)` (audio), `forebay.Patches(size, at=...)` (random or grid patches of images, 3D volumes and Zarr arrays) or `forebay.TokenWindows(n)`, and
`Plan(batching=forebay.Buckets(...) | forebay.Budget(...))` groups samples by shape or duration. Sources, given to
`forebay.Pipeline(plan, *sources)`: `forebay.Image`, `Video`, `Audio`, `Tokens`, `Text` (captions, ops and a
tokenizer), `Tensor`, `Fields("col", ...)` (extra dataset columns), `Bytes`, and `forebay.Python(fn)` for any
per-sample Python. Each source's `name=` is its batch key. A mask, depth map, flow,
points or boxes follow the image when their source says so: `forebay.Tensor("mask", role=forebay.Role.MASK,
belongs_to="image")`. Stages after the sources: `.transform(...)` (sizing, geometric and photometric ops in one
chain), `.mixup`, `.mosaic`, `.heatmaps`, `.map(fn)` (batch dict to batch dict, torch), `.kernel(...)` (your
own Triton). Outputs: `.to_torch(device)`, `.to_numpy()`, `.to_jax(...)`, `.to_dlpack(...)`.

[reference/mapping.md](reference/mapping.md) maps torchvision, timm and albumentations ops, `DataLoader`
arguments and `__getitem__` patterns to forebay, with what is exact and what is only close. Read it before
mapping the transforms. Rules that catch people:

- **Ops run in one fixed order**: geometric, RandAugment, colour, blur, noise, Normalize, erasing. Listing them
  out of order is an error, so list them in that order. Pointwise colour ops commute with flips and affines, so
  a `Compose` that puts colour first converts by reordering; an order that changes the result cannot be
  expressed (use `.map` or a kernel for that op).
- **Draw per sample.** torchvision v2 transforms called on a batched tensor draw one set of parameters for the
  whole batch. Never put a random torchvision transform in `.map`; use forebay's ops, a kernel, or `forebay.Python`.
- **`forebay.Python(fn)` is the escape hatch, not the fast path.** It runs in threads, so pure-Python work serialises
  on the GIL; use it for one op forebay lacks, not for the whole sample.
- The batch is a **dict**, not a tuple. If the training loop unpacks `images, labels = batch`, adapt the loop,
  not forebay.
- No `.cuda()`, no `pin_memory`: batches are made on the device and are ready on the current CUDA stream.
- `pipe.steps()` never ends; use `pipe.epoch(e)` for one epoch, or break at `plan.epoch_bounds(e)`.
  Step numbers are global: the step within epoch `e` is `step - plan.epoch_bounds(e)[0]` (for a "max steps"
  cap).
- Labels arrive on the device. An evaluation loop that compared CPU predictions with CPU labels now compares on
  the GPU.
- Resume with `pipe.state_dict()` / `pipe.load_state_dict()`, saved with the model checkpoint.
- Evaluation pipelines: `last=forebay.Last.PARTIAL` and `.to_torch(device, max_failures=0)`, so a replaced
  sample raises instead of changing accuracy.
- `forebay.Resize(n), forebay.CenterCrop(m)` centres the crop exactly; torchvision's `Resize` + `CenterCrop` rounds the resized
  size and the crop offset to whole pixels. The crops can sit up to half an output pixel apart, which shows as a
  few levels of pixel difference on some images (step 5 separates it from a real mismatch).
- `forebay.ColorJitter` follows torchvision **v2** on tensors. v1 `ColorJitter` on PIL images rounds each step to
  whole levels and lands about one level away.

Look up each call's exact signature with `help(...)` in the installed package; the docstrings are the
reference. The online docs are at https://forebay.readthedocs.io/en/latest/ (the PyTorch migration guide is
`guides/migrate-pytorch/`, data ingest is `guides/ingest/`).

## 5. Prove it matches

Write `check_forebay.py` next to the new loader. It must run the original loader and the forebay pipeline on the
same data and assert, with numbers printed:

1. **Rows and labels, exactly.** Same samples per epoch, same label for each row, same class names and codes,
   same split membership. With `shuffle=forebay.Shuffle.NONE` against a sequential reference, the row order
   matches too.
2. **Pixels, within a tolerance.** With the random ops off on both sides (an eval transform: resize, centre crop,
   normalize), compare the tensors per image. Report the mean and max absolute difference in 0-255 units and the
   PSNR. Resize filters differ, so expect about one level, not zero.
3. **Random augmentation, by distribution.** forebay draws from the seed and each sample's draw key (`batch["draw"]`, its position), torch from per-worker RNGs,
   so batches cannot match draw for draw. Compare the distributions of each random decision (crop area and
   aspect, flip rate, op choice, magnitudes, per-class counts under weights) over thousands of samples, with a
   stated test (KS for continuous, total variation for categorical).
4. **Shapes, dtypes, devices and keys** of everything the training loop reads.
5. **No silent replacements**: `batch["failures"] == 0` on every batch.

[reference/verify.md](reference/verify.md) has the code for each check and the tolerances that the forebay zoo
uses. A difference you cannot remove is a finding: report it with its size, do not loosen the tolerance until it
passes.

## 6. Measure both

Measure the original loader and the forebay pipeline the same way, with the optimize-loader skill's
`scripts/measure.py` (`measure(make, seconds=20)`): warm page cache, an idle machine, at least 10 batches and
20 seconds after a warm-up, the batch consumed on the device, three repeats. It also reports the RAM each adds
(the machine's anonymous and shared memory, which covers worker processes). Give the original its best
`num_workers`: try 4, 8, the core count and 1.5 times it, with `persistent_workers=True`, and report the best.
Report samples per second for both. Then call `pipe.explain()` and include
its verdict.

Before the first run, and always for a container or a shared machine, print `pipe.resources()` on the pipeline as
it will run (with its `to_torch(...)`). It lists the host, pinned and GPU memory each source will take, against what
the machine has free, with the setting behind each line. The original's `num_workers` processes and `pin_memory`
buffers are gone, while forebay pins its staging regions, so a container sized for the old loader may need its
memory limit rechecked. For a remote dataset it also suggests a local cache (`forebay.tuning.IO(cache_mb=)`):
mention it in the report, but leave it off in the comparison, which is about the conversion. Tuning, priming and the other speed levers are the **optimize-loader** skill: do not mix them into
the conversion, so the check above stays about correctness.

## 7. When forebay does not fit

Say so plainly, with the reason, rather than forcing a port:

- A stream of unknown length or a generator with no index (an `IterableDataset` that produces samples on the
  fly). WebDataset shards, TFRecord and JSONL are fine: they are indexed in place.
- A sampler that changes within an epoch from training state (online hard example mining by loss). Between
  epochs it works: build each epoch's `Plan` with new `weights=` from the previous epoch's measurements.
- A format no source decodes (the sources read JPEG, PNG, WebP, AVIF, FBZC, H.264, HEVC, AV1, FLAC, WAV, AAC and
  raw tensors). Other bytes still work through `forebay.Python(fn)`, at Python speed.
- Augmentations with no forebay op (AutoAugment, TrivialAugment, AugMix, elastic distortions): a Triton
  `.kernel`, `.map` with per-sample torch code, or `forebay.Python`.

## 8. Report

End with: the files written; the inventory table; each check with its numbers and pass/fail; any difference
that remains, with its size and cause; both rates and the machine; `explain()`'s verdict; and what was not
converted and why.
