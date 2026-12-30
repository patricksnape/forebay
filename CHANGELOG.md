# Changelog

All notable changes to forebay are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/) on PyPI and [SemVer](https://semver.org/) on crates.io
(`0.1.0rc1` is `0.1.0-rc.1`). Each release's section is also its GitHub release notes.

## [Unreleased]

## [0.1.1] - 2026-12-30

### Changed

- `Pipeline.transform()` now keeps `uint8` images as `uint8` (`[0, 255]`) by default across
  photometric, blur, noise, and erasing ops (`ColorJitter`, `Grayscale`, `RandomGrayscale`,
  `RandAugment`, `GaussianBlur`, `RandomErasing`, `Occlude`) unless `Normalize` or an explicit
  `dtype=` is given. Internally, the fused CPU and GPU augment passes still compute in
  `float32` for precision and round back to `uint8` once at the end (clamped, ties to even).
  Pass `dtype=forebay.DType.FLOAT32` (or `torch.float32`) to request `[0, 1]` float output.

### Added

- Fused CPU and GPU augment passes (`forebay.augment.fused`, `AugmentExec`, `CpuAugmentExec`,
  and the Triton augment kernels) now support `uint8` output when `Normalize` is not present.
  Passing `dtype=forebay.DType.UINT8` together with `Normalize` raises `ValueError`.
- Geometric transforms (`RandomScale`, `RandomCrop`, `HFlip`, `VFlip`, `RandomAffine`) and
  `MASK` followers now work on non-RGB8 `Pixels` columns (such as 4-band `uint16` TIFFs), and
  `Normalize(..., scale=)` allows normalizing against raw DN statistics (e.g. `scale=1.0`).
- `forebay-pointcloud` PLY decoder now supports optional `rgb` (`red`/`green`/`blue`, `float32`
  `[N, 3]`), `normals` (`nx`/`ny`/`nz`, `float32` `[N, 3]`), and `label` (`label`/`segment`,
  `int32` `[N]`) properties.
- `forebay.index.zarr` now supports Zarr v2 (`.zarray`) arrays (`order="C"`, `zstd`/`blosc`,
  `dimension_separator`).
- `forebay.text.Tokenizer` now supports keyword-only `attention_mask=True` and
  `token_type_ids=True` options, with matching key helpers `forebay.keys.attention_mask_of` and
  `forebay.keys.token_type_ids_of`.
- `zoo/scenes_vggt` now uses a fused Triton `unproject_kernel` via `pipe.kernel(...)` (`+8.4%`
  as-is, `+43.2%` primed end-to-end on `wildrgbd`).
- Added six new zoo entries covering modern ML workloads: `geo_torchgeo`, `weather_zarr`,
  `pc_pointcept`, `track_cotracker`, `video_sam2`, and `wm_action_video` (with `geo_torchgeo`
  and `track_cotracker` running zero-Python and `video_sam2` using native `Tensor(..., rate=)`).

### Fixed

- `forebay_codec::image::is_lossless`, `lossless_size`, and `lossless_decode_rgb` now detect
  `FBZC` blobs under `Format::Auto`. Previously, lossless datasets primed with
  `forebay.priming.prime_for` that selected `FBZC` (such as `wildrgbd/primed` or PNG image +
  mask datasets) failed to decode under the default `Image()` format while reporting
  `verify: ok`.
- `image::native::info` now recognizes `FBZC` blobs instead of falling through to JPEG.
- `forebay.priming.prime_for` now keeps non-RGB8 `Pixels` columns verbatim (`codec=None`) and
  rejects explicit `codec=` or `PrimeStore.OUTPUT`, preventing silent conversion of multi-band
  `uint16` images to 8-bit RGB PNGs.
- Priming row reordering (`forebay._shards`) now preserves inner array dtypes (such as `float32`
  list columns) instead of widening them to `float64`.
- Video priming now disables B-frames (`-bf 0` / `max_b_frames = 0`) when re-encoding with an
  explicit GOP and allows keeping source H.264 verbatim when `short_side is None` and it fits
  within the byte budget.
- Fixed shared-video handling (e.g. LeRobot v3 MP4s): deduplicated shared blobs when sampling in
  `choose_gop`, remapped `UnitTable` units by `(object, offset, len)` in `gop._sample_pipe`,
  deduplicated `VideoRows::media_bytes` in `explain()`, and reported unique video count in
  `Facts::videos`.
- `_nvjpeg_path()` now checks `torchvision.libs/` as a fallback when discovering `libnvjpeg`.
- `nvJPEG` decoding now checks for the trailing EOI marker (`has_eoi`) so truncated JPEGs fail
  cleanly instead of returning corrupted pixels (and updated `test_corrupt_jpeg.py` to expect
  all corrupt JPEGs to fail on GPU too).
- `forebay._arrays.dtype_name` now handles `forebay.DType` enums (using `.value` instead of
  `.name`) and NumPy scalar types (`np.float16`, etc.), fixing `transform(dtype=forebay.DType.FLOAT16)`
  and similar callers.
- Clarified the `Resize, Pad` error message in `forebay.sizing` so it is clear that `Pad` is
  only accepted after `ResizeShortestEdge`.
- Fixed `ruff` docstring formatting (`D205`) in `forebay.keys`, `mypy --strict` errors, and
  `ty` errors across the Python package.

## [0.1.1rc1] - 2026-12-29

### Changed

- `Pipeline.transform()` now keeps `uint8` images as `uint8` (`[0, 255]`) by default across
  photometric, blur, noise, and erasing ops (`ColorJitter`, `Grayscale`, `RandomGrayscale`,
  `RandAugment`, `GaussianBlur`, `RandomErasing`, `Occlude`) unless `Normalize` or an explicit
  `dtype=` is given. Internally, the fused CPU and GPU augment passes still compute in
  `float32` for precision and round back to `uint8` once at the end (clamped, ties to even).
  Pass `dtype=forebay.DType.FLOAT32` (or `torch.float32`) to request `[0, 1]` float output.

### Added

- Fused CPU and GPU augment passes (`forebay.augment.fused`, `AugmentExec`, `CpuAugmentExec`,
  and the Triton augment kernels) now support `uint8` output when `Normalize` is not present.
  Passing `dtype=forebay.DType.UINT8` together with `Normalize` raises `ValueError`.
- Geometric transforms (`RandomScale`, `RandomCrop`, `HFlip`, `VFlip`, `RandomAffine`) and
  `MASK` followers now work on non-RGB8 `Pixels` columns (such as 4-band `uint16` TIFFs), and
  `Normalize(..., scale=)` allows normalizing against raw DN statistics (e.g. `scale=1.0`).
- `forebay-pointcloud` PLY decoder now supports optional `rgb` (`red`/`green`/`blue`, `float32`
  `[N, 3]`), `normals` (`nx`/`ny`/`nz`, `float32` `[N, 3]`), and `label` (`label`/`segment`,
  `int32` `[N]`) properties.
- `forebay.index.zarr` now supports Zarr v2 (`.zarray`) arrays (`order="C"`, `zstd`/`blosc`,
  `dimension_separator`).
- `forebay.text.Tokenizer` now supports keyword-only `attention_mask=True` and
  `token_type_ids=True` options, with matching key helpers `forebay.keys.attention_mask_of` and
  `forebay.keys.token_type_ids_of`.
- `zoo/scenes_vggt` now uses a fused Triton `unproject_kernel` via `pipe.kernel(...)` (`+8.4%`
  as-is, `+43.2%` primed end-to-end on `wildrgbd`).
- Added six new zoo entries covering modern ML workloads: `geo_torchgeo`, `weather_zarr`,
  `pc_pointcept`, `track_cotracker`, `video_sam2`, and `wm_action_video` (with `geo_torchgeo`
  and `track_cotracker` running zero-Python and `video_sam2` using native `Tensor(..., rate=)`).

### Fixed

- `forebay_codec::image::is_lossless`, `lossless_size`, and `lossless_decode_rgb` now detect
  `FBZC` blobs under `Format::Auto`. Previously, lossless datasets primed with
  `forebay.priming.prime_for` that selected `FBZC` (such as `wildrgbd/primed` or PNG image +
  mask datasets) failed to decode under the default `Image()` format while reporting
  `verify: ok`.
- `image::native::info` now recognizes `FBZC` blobs instead of falling through to JPEG.
- `forebay.priming.prime_for` now keeps non-RGB8 `Pixels` columns verbatim (`codec=None`) and
  rejects explicit `codec=` or `PrimeStore.OUTPUT`, preventing silent conversion of multi-band
  `uint16` images to 8-bit RGB PNGs.
- Priming row reordering (`forebay._shards`) now preserves inner array dtypes (such as `float32`
  list columns) instead of widening them to `float64`.
- Video priming now disables B-frames (`-bf 0` / `max_b_frames = 0`) when re-encoding with an
  explicit GOP and allows keeping source H.264 verbatim when `short_side is None` and it fits
  within the byte budget.
- Fixed shared-video handling (e.g. LeRobot v3 MP4s): deduplicated shared blobs when sampling in
  `choose_gop`, remapped `UnitTable` units by `(object, offset, len)` in `gop._sample_pipe`,
  deduplicated `VideoRows::media_bytes` in `explain()`, and reported unique video count in
  `Facts::videos`.
- `_nvjpeg_path()` now checks `torchvision.libs/` as a fallback when discovering `libnvjpeg`.
- `nvJPEG` decoding now checks for the trailing EOI marker (`has_eoi`) so truncated JPEGs fail
  cleanly instead of returning corrupted pixels.
- `forebay._arrays.dtype_name` now handles `forebay.DType` enums (using `.value` instead of
  `.name`) and NumPy scalar types (`np.float16`, etc.), fixing `transform(dtype=forebay.DType.FLOAT16)`
  and similar callers.
- Clarified the `Resize, Pad` error message in `forebay.sizing` so it is clear that `Pad` is
  only accepted after `ResizeShortestEdge`.
- Fixed `ruff` docstring formatting (`D205`) in `forebay.keys` and `mypy --strict` errors across
  the Python package.

## [0.1.0] - 2026-12-27

Forebay 0.1.0 is the first stable release. Install it with `python -m pip install forebay`
on CPython 3.12 or later. The [first batch tutorial](https://forebay.readthedocs.io/en/v0.1.0/getting-started/first-pipeline/)
runs on the CPU with generated images.

### What you can do

- Index existing files or prepare a copy for repeated training. Read images, video, audio,
  text and tensors from local storage or object stores and combine them in one batch.
- Plan sampling, shuffling, bucketing and distributed splits from a seed. Inspect the samples
  at a step, replay a batch and resume training from a checkpoint.
- Deliver batches to NumPy, PyTorch, JAX and other DLPack consumers. On supported NVIDIA GPUs,
  decode media and run transforms directly on the device.
- Check a pipeline before training, estimate its memory use and measure how long training waits
  for data. Compare loaders on 26 workloads in the [examples](https://forebay.readthedocs.io/en/v0.1.0/examples/).

### Upgrading from a release candidate

The Python and Rust library code matches the last release candidate. If you are coming from
an earlier candidate, use `pipe.steps()` for continuous training or `pipe.epoch(0)` for one pass.
Use `batch["failures"]` to check for failed samples. See the [changelog](https://forebay.readthedocs.io/en/v0.1.0/help/changelog/)
for the full API changes, migration notes and fixes.

## [0.1.0rc5] - 2026-12-27

### Added

- `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...))` takes the processors of Qwen2-VL, Qwen2.5-VL and
  Qwen3-VL, and writes `image_grid_thw` and `position_ids` beside the other columns.
  `forebay.Image(forebay.ingest.Chat.IMAGES, select=forebay.Patches())` delivers their patches, which equal the
  processor's.
- `forebay.priming.prime_for` stores the images of conversations at the size their processor gives them, as JPEG (quality
  95, full colour) or, for lossless sources, PNG.
- `Plan(units=forebay.RandomRows(group, count=, max_rows=))` makes a sample of several random rows of a group, such as
  the frames of a scene, and delivers `[samples, rows, ...]`. Each step draws the number of rows, and `max_rows` limits
  the rows of one GPU's batch. The rows of a sample are all different, or drawn with `replacement=True`.
- `Plan(batching=forebay.RandomSize(sizes))` gives every step one image size, drawn from a list.
- `forebay.RandomResizedCrop(at=forebay.Point(x, y))` centres the crop on a point that two columns of the dataset give, and
  `ratio=None` keeps the output's shape. `forebay.Patches(at=)` takes a `Point` too.
- `forebay.ColorJitter` and `forebay.RandomGrayscale` take `same_in_sample=`, the probability that all images of a sample
  of `RandomRows` get the same colours.
- `forebay.Image(role=forebay.Role.DEPTH)` reads depth maps stored as images, with their values kept.
- `forebay.Interpolation.LANCZOS` resizes images with PIL's antialiased Lanczos filter, on the CPU and the GPU.
- `Plan(units=forebay.Patches((height, width)))` cuts patches of 2D images at their own resolution, at random
  (`per_row=` of each image) or on a grid (`at=forebay.Grid(stride=)`). Masks, one-channel images,
  points and boxes follow the patch.
- Several `forebay.Image` sources may read one column, each with a `name` and transforms of its own. The image is read and
  decoded once. `forebay.Image(random_group=)` is a label for its random choices: images with different labels crop, flip
  and change colour independently, as the multi-crop of DINO needs.
- `Pipeline.block_masks(forebay.BlockMasks(grid, ratio=, p=))` draws block masks of each image's patches, as BEiT, iBOT and
  DINOv2 do, with the number of masked patches in host memory.
- `forebay.RandomSolarize(threshold, p=)` inverts the bright values of an image, as torchvision's `RandomSolarize`.
- `forebay.Grayscale()` converts images to one grey channel after the colour transforms, as torchvision's `Grayscale`.
  `Normalize` then takes one mean and one standard deviation.
- A pipeline whose source names a column that the dataset does not have raises when it is built, and suggests the
  nearest name. The error came with the first batch.
- `forebay.Tensor("boxes")` without `role=` beside transforms that move the image warns, as `Fields("boxes")` does.
- `forebay.index.table` and `index.files` warn about image files when all of them are of formats that forebay does not
  read, such as BMP and GIF.
- `batch["flip"]` of a video pipeline with `HFlip` says which clips were mirrored.
- `classes=` of `forebay.ingest.images` and `forebay.ingest.video`, and `--classes` of the commands, give the class names in
  label order: pass a validation split `train.dataset.classes`. A class folder that is not in the list raises an error.
- `forebay.ingest.video` finds `.avi`, `.3gp`, `.3g2`, `.f4v`, `.mka`, `.m4b` and `.oga` files in a directory too, and warns
  about media files of formats that it does not store.
- The `forebay` command, which `python -m forebay` runs too: `forebay index`, `ingest`, `info`, `calibrate`,
  `video-savings`, `report` and `kernels`. Each calls one Python function, and its options have the names of the function's parameters.
  `--json` prints a result as JSON. An error is one line, with the traceback under `--traceback`. The commands `python -m forebay.tools.*` and
  `python -m forebay.kernels.aot` are gone. `python -m forebay` alone prints the help, and `forebay info` what it
  printed before. See the page Command line of the API reference.
- `forebay.ingest` writes a new dataset from data you have: `images`, `video`, `tensors`, `parquet` and `volumes`.
  Images, videos and tensors had a command only. Each takes the output directory first and its options by name, takes a
  `Path`, returns a `forebay.index.Indexed` as the indexers do, and logs its progress. `seed=None` keeps the order of the
  input, which was `--seed -1`. `forebay.tools.ingest_volumes.ingest` and `ingest_parquet.ingest` are
  `forebay.ingest.volumes` and `parquet`, and `msd_cases` is `forebay.ingest.msd_cases`.
- Every path argument takes a `pathlib.Path` as well as a string: `forebay.Dataset`, `forebay.index.*`,
  `forebay.writer`, `forebay.prime`, `Tuning.save` and the others. Give a URL as a string: a `Path` drops one of its
  slashes, and raises.
- `forebay.Schedule({0: Mixture(...), step: Mixture(...)})` changes a mixture's shares at given steps, for row and
  token plans. Each group's pass goes on across a change: no sample is skipped or seen twice. A checkpoint loads into
  a plan whose schedule matches up to the checkpoint's step, so later phases can be added during a run.
- `forebay.add_to_torch_trace(torch_trace_path)` adds forebay's timeline to a trace that `torch.profiler` exported, on the
  same clock. While a torch profiler records, the wait for a batch and each `.map` stage are ranges of it
  (`forebay.wait`, `forebay.map.<Stage>`). `forebay.trace()` without a path records for it.
- `forebay.log`: forebay's log, written by the engine on a thread of its own. `forebay.log.set_level(forebay.log.Level.DEBUG)`
  sets how much (`DEBUG`, `INFO`, `WARNING` or `ERROR`; `INFO` by default, a few lines per run), and
  `forebay.log.set_sink(...)` sets where: `Stderr()`, `File(log_path)`, `Logger()` for Python's `logging`, a function of one
  record, or `None`. `forebay.log.recent()` returns the last records, and `forebay.log.report_crashes()` writes them when
  the process crashes. Storage that fails or asks for fewer requests, a step waited for 30 s, and a crash in an engine
  thread are now logged.
- A running loop logs its samples per second and its wait for data every minute (`forebay.log.set_progress(interval_ms=)`),
  and each epoch of ten seconds or more ends with a summary. `pipe.stats()` has `wait_ms_p50`, `wait_ms_p95`, `step_ms_p50`
  and `step_ms_p95`, and its percentiles cover the whole run after the first batch.
- `plan.quality()` measures how close a plan's order comes to a true shuffle: coverage, ranks, epochs, storage order and
  how evenly each batch holds the classes. It reads no data, and `quality.ok` suits a test.
- `pipe.check()` reports batches that mix their classes badly, missing labels, local files that are gone and a batch larger
  than an epoch.
- `Plan(where="label != None")` keeps the rows that have a value, and `where="label == None"` those that do not.
- `forebay.index.files` warns when a pattern such as `**/*.jpg` leaves out files of the same format named `.JPEG`.
- `pipe.diversity()` and `pipe.tradeoffs()` report the spread of the label counts between batches. Distinct labels alone
  scored a large batch near 1 however unevenly it held them.
- `forebay.errors`: a loop raises `StepFailed` (every sample of a step failed), `TooManyFailures` (`max_failures`,
  `max_failure_rate`) or `ReadFailed` (reads keep failing). Each is a `RuntimeError` with a `samples` list, and its message
  names each sample's row, file and reason.
- `pipe.failed_samples()` lists the samples that failed in the steps delivered so far. The warning at a loop's first failed
  sample lists that step's.
- `to_torch(on_failure=forebay.OnFailure.ZERO)` sets each failed sample to zero in place, with `batch["valid"]` False,
  instead of replacing it: use it for evaluation.
- `forebay.tuning.IO(retry=forebay.tuning.Retry(...))` sets how long a failing read of a remote store is sent again, and the
  waits in between, in milliseconds. A store that answers 429, 503 or `SlowDown` gets longer waits (0.5 to 30 s) than a lost
  connection (20 ms to 2 s). `pipe.explain()` reports the reads that were sent again.
- `forebay.Fields("label", missing=-100)` sets what a missing integer or class is delivered as (default -1), for a loss
  that ignores that class.
- Boxes and points in a list column of the table follow their image's crops and flips:
  `forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=32)` reads one, and `forebay.index.table` takes
  `(n, 4)` arrays or nested lists. A pipeline warns when `Fields` delivers boxes or points as
  stored beside transforms that move the image.
- `forebay.index.table(classes={"species": names})` and `forebay.writer.Category(classes=names)` fix the codes of a column of
  names. Pass a validation split the training split's (`forebay.attributes(train).names["species"]`): the codes followed the
  names present in each split, so a split without a class numbered the others differently.
- `forebay.tuning.Loader(placement=forebay.options.Placement.LOOP_CACHE)` keeps a pipeline's threads on the CPU cores that share a
  last-level cache with the training loop. `forebay.tune` tries it for pipelines of tensors and tokens, which it speeds up
  on processors with several such groups of cores.
- `forebay.attributes` of a folder of videos (`SourceKind.FOLDER`) has each video's `label`, its first sub-directory, and
  that of a `forebay.Pack` each image's class number. `forebay.Fields("label")` delivers them.

### Changed

- Patches decompressed on the GPU cache 256 MiB of volume chunks by default. To disable the cache,
  set `forebay.tuning.Pools(gpu_pool_mb=0)`.
- With nvCOMP available, `forebay.priming.prime_for` measures PNG and FBZC for lossless images before
  choosing the format. Both preserve pixels. Pass an explicit codec to skip this comparison.
- The loader zoo compares each loader with optimised PyTorch in linked A100 and local Ryzen tabs.

- `forebay.Video()` decoding on the CPU for a GPU uses the loader's threads, all cores by default, instead of half the
  cores. Several cameras share the cores, and long clips in small batches decode on several threads each.
- Video with audio or tensor columns decodes as many batches at once as video alone: three staging buffers no longer limit it.
- AVIF images decode about twice as fast, to the same pixels: the conversion from YUV to RGB is vectorised.
- `forebay.Video()` decodes on the CPU, with a warning, where the driver's NVDEC library is missing, as in a container without
  the `video` driver capability. It raised an error. `decode=forebay.VideoDecode.NVDEC` and `HYBRID` still do.
- `Plan(shuffle=)` takes `forebay.StorageWindow`, and `Plan(window=)` is removed: a window plan is one more way to order
  an epoch. `Plan.view(shuffle=)` and `Pipeline.view(shuffle=)` take one too.
- `Plan(batching=)` takes the batch rules `Distinct`, `Homogeneous` and `PerBatch`, and `Plan(rule=)` is removed. A rule
  with `Shuffle.NONE`, `Runs` or `Blocks` raises, because a rule composes its batches from a window.
- `forebay.On` says where a step runs, and replaces the enums `Jpeg`, `Jpeg2000`, `Tiff`, `Decompress` and `ResizeOn`:
  `Image(jpeg=forebay.On.GPU, resize_on=forebay.On.GPU)`. Each argument refuses the members it cannot use.
- `forebay.CropBox("box", jitter=(0.2, 0.1))` crops images and clips to a box of the dataset or of an annotation set, as
  the first of the transforms. It replaces `crop=` and `jitter=` of `Rows` and `Clips`. A box also crops clips that cover
  whole videos and clips at a row's time. `Rows(within=)` alone reads each region's whole image.
- `Clips(at=)` takes one placement: `Anywhere()` (the default), `Keyframe()`, `Even()`, `Grid()` or
  `RowTime("timestamp", clamp="episode_index")`. It replaces `align=`, `cover=`, `clamp=` and `at=` as a string, and the
  enum `forebay.Align`. `Clips(group=)` refuses the placements that rows of frames cannot have.
- `forebay.RandomScaleCrop` is now two transforms, `RandomScale` and `RandomCrop`, which still run as one resample.
  `RandomScale` takes factors, `scale=(0.5, 2.0)`, in place of exponents of 2, and `stretch=` a factor too. `RandomCrop`
  also works alone.
- `forebay.ResizeShortestEdge(divisibility=n)` is now a transform of its own after it, `forebay.Pad(multiple_of=n)`.
  Without a `Pad`, the canvas is not rounded up.
- `forebay.Blocks(block, window=)` is now `Blocks(block, mix=)`.
- `forebay.Image(select=forebay.Patches())` replaces `select=forebay.Tiles()` for conversations with images, and
  delivers the patches alone. The overview, each whole image resized to one patch, is a second `forebay.Image` of the
  column with a `forebay.Resize((512, 512), interpolation=forebay.Interpolation.LANCZOS)`; both come from one decode. The
  column `image_tiles` is `image_patches`, which does not count the overview. Tokenize the conversations again.
- Decoders (`forebay.Tensor(decoder=)` and the images of conversations) decode `Tuning.python.steps_in_flight` steps at
  once where a step takes 2 ms or more. They decoded one at a time, so small batches left most cores idle.
- The images of conversations equal the processor's pixels. They differed by up to 39 levels of 255 beside sharp edges.
- `forebay.Patches(size, per_row=, at=)` replaces `forebay.Boxes(size=, per_row=, center=)` and
  `forebay.Grid(column, size=, stride=)`. `at=` takes `forebay.Anywhere()`, `Foreground`, `ByClass` or
  `forebay.Grid(stride=)`, which now describes only the spacing: `Grid("t2m", size=s, stride=t)` is
  `Patches(s, at=Grid(stride=t))`.
- `.transform` moves only the masks, boxes and points that belong to the images it transforms (`belongs_to=`). With
  several images, a chain on one of them moved the others' too. Transforms that size an image may now follow the
  transforms of another image.
- `forebay.Pixels(channels=1)` converts colour images to grey. They failed to decode. JPEGs read as one 8-bit channel
  decode only their brightness, and only the crop, with DCT scaling as RGB ones do.
- `batch["start"]` of `forebay.Audio` is in seconds, as it is for video. `batch["start_sample"]` is the same position in
  samples, which `start` was.
- `Resize`, `CenterCrop`, `RandomResizedCrop` and `ResizeShortestEdge` check their sizes, and `.map` and
  `forebay.Python` that they were given a function, when they are made.
- Masks, depth, flow and images that only geometric transforms move are sampled at float32 coordinates, as the images of
  the other transforms were: 3 to 17 times faster on a consumer GPU. A mask pixel whose sample point falls on the edge
  between two pixels may take the other one. `ColorJitter` after a crop or an affine samples the images once, not twice,
  and holds one more float32 batch on the GPU while it runs.
- RandAugment's rotations, shears and translations of images use float32 too: about 2 times faster on a consumer GPU with
  the default settings. An op's result may differ from PIL's by one level of 255, in under 1% of the pixels.
- **The default GPU resize gives different pixels.** `BILINEAR` on the GPU is now the antialiased filter of PIL and
  torchvision, as it already was on the CPU, and `BICUBIC` keeps every weight at strong downscales. With the default
  settings, in 64 photos resized to 224 x 224, bilinear pixels from the GPU moved by 1.3 levels on average and by at
  most 53, and now match the CPU's to 1 level. `BICUBIC` pixels moved by 0.2 levels on average and by at most 16 on the
  CPU, whose passes now run in PIL's order, and 14 on the GPU. A model trained on the old GPU pixels sees slightly
  different images. Pipelines ran at the same speed to within 2%, except bilinear resizes of 1600 x 1200 JPEGs decoded
  with nvJPEG, which are 3.9% slower. Letterboxed JPEGs resize 1.6 times faster on the CPU. Video keeps its own bilinear
  sampling on both devices.
- Images of layouts other than 8-bit RGB (masks, 16-bit and floating-point images) load much faster: on a 6-core CPU, 3 to
  17 times where the CPU resizes them, and 1.2 to 5.8 times where the GPU does. `AREA` resizes of 8-bit RGB on the
  CPU are 1.8 times faster and `NEAREST` ones 1.2 times. A 16-bit sample resized on the CPU may differ from before by
  1 level of 65535.
- `.heatmap` on a GPU computes only the parts of each map near its point: 2.4 times faster for 98 points on 256 x 256
  images.
- `.mosaic` on the CPU is 1.2 times faster, and 1.5 times without HSV.
- `.mosaic` and `.mixup` raise an error for an image whose mask, points or other targets they would leave behind. They
  changed the image alone, so the targets no longer fitted it.
- A label outside `Mixup(num_classes=)` is an error. It gave targets that did not add up to 1.
- Transforms refuse settings that cannot work, such as `Normalize(std=)` of 0, a negative `ColorJitter` or a reversed
  range. `Plan` refuses a batch that its ranks do not divide and a `where=` that does not parse as it is made.
- `pipe.check()` reports fields and texts that the dataset does not have, and buffers that do not fit in the free memory.
  A loop raises a `MemoryError` before it allocates page-locked memory that is not there, where the kernel ended the
  process. An error of a full GPU says what the pipeline holds on it and which settings size it.
- `pipe.explain()` no longer calls a run loader-bound when the GPU was still busy with earlier steps while the loop
  waited, or after a handful of batches: `loader_bound` is `None`. A measured `ceiling` decides the verdict.
- `load_state_dict` warns when the transforms differ from the saved ones, and when a state has no plan to compare.
- `Plan(last=)` defaults to `Last.PARTIAL` with `shuffle=forebay.Shuffle.NONE`: an evaluation in order counts every sample
  once. It filled the last batch from the next epoch. Other plans still default to `Last.WRAP`, and
  `forebay.Epochs(advance=False)` warns when that makes samples count twice.
- A `Pipeline` is no longer iterable: `for ... in pipe` never ended, unlike a PyTorch `DataLoader`. Use `pipe.epoch(e)`
  for one epoch, `forebay.Epochs(pipe)` for a trainer, or `pipe.steps()` for batches without end.
- `.transform` takes `float32` images in `[0, 1]`, such as the ones a `.map` returns, as well as `uint8`. `RandAugment`
  still needs `uint8`.
- `.mixup` takes `uint8` images, and returns them as `float32` in `[0, 1]`.
- Transforms, `Mosaic` and `Mixup` take their options by name: `RandomResizedCrop(224, scale=(0.2, 1.0))`. The first argument
  may stay unnamed, and so may the mean and standard deviation of `Normalize` and the four strengths of `ColorJitter`.
  `Mixup(num_classes=)` has no default: it was 1000.
- The modules `forebay.arrays`, `clips`, `offsets` and `windows` are private.
- Names for special jobs moved from the top level to their module: `Kernel`, `In` and `Out` to `forebay.kernel`;
  `Placement`, `CacheStore` and `BlobFilter` to `forebay.options`; and `PipelineStats`, `ResumeState`, `Capabilities`,
  `Gpu` and `Rule`, for annotations, to the new `forebay.types`.
- `forebay.tune` stops a trial after about a second unless the value is ahead, and repeats only values that stay ahead.
  Before it keeps a value, it measures the settings it would replace once more.
- The example pages, the guides to custom loaders, formats, kernels, raw pointers and logging, the introductions of the API
  reference and the development pages are rewritten to start from what you want to do. No heading link changes.
- The data guides show how to filter annotated rows, pair captions with images, read clips and audio,
  and check tensor and array shapes on the CPU. The FAQ groups fixes by symptom. The coding agents
  guide covers all three skills, including trainer integration.
- The guides show how to check a batch before training, compare shuffles and diagnose slow reads.
  The multi-GPU and framework examples show how to verify the split between ranks and resume a run.
- The functions of `forebay.index` refuse a directory that holds a dataset which `forebay.ingest`, `forebay.writer` or
  `forebay.prime` wrote, whose place the index took without a word. `overwrite=True` replaces the dataset and deletes its files,
  except those that the new manifest names. An indexed dataset gets a new version as before.
- `Indexed.replaced` is the manifest version that a result took the place of. The commands print it.
- `forebay.index.union` raises an error for one dataset, and for a column that is text in one dataset and numbers in another.
- `source` and `shard` of `forebay.index.shards`, `lines` and `tfrecord` have the file's whole path or URL, so the path
  opens. It lacked the leading slash, or the `s3://`. Annotations joined to such a dataset by `source` need the new keys.
- `forebay.index.lines` refuses compressed and binary files, which gave rows of garbage.
- `forebay.index.tfrecord` raises when a feature holds another type than its spec reads. Every row had a missing value.
- `forebay.ingest.parquet` raises when a later file has a column that the first lacks, which it dropped.
- A `.csv` table keeps a column as text when a cell is not written as a number, such as `007`, which became 7. Two columns
  of one name, and a row with more cells than the header, raise an error, and blank lines are skipped. `.tsv` tables, and
  extensions in capitals, are read too. `forebay.index.table` warns about the rows of a table's file without a path.
- A class folder without samples keeps its number in `label` and its name in `Dataset.classes`, with a warning, for
  `forebay.index.files` with a glob, `forebay.ingest.images` and `forebay.ingest.video`. The classes after it had other
  numbers than in a split with samples in every folder.
- `forebay.ingest.images` raises when a file cannot be read, where it left the file out as not an image. The warning about
  the files left out counts them by extension, names formats that forebay does not read, such as BMP and GIF, and covers
  images directly in `images_dir`.
- `forebay.ingest.video` leaves out damaged files with a warning, as `forebay.ingest.images` does, instead of stopping at
  the first. It warns when its inputs give the files no class although they are in several folders.
- `forebay.ingest.tensors` searches the subfolders of a directory.
- `Template.columns` returns the columns and the categories among them, with the class names in label order.
  `Template.categories` is gone.
- `Indexed.manifest_path` is always an absolute path or a URL. It was relative when a relative `root_dir`, `shards_dir` or
  `lance_dir` was given.
- A tokenizer given as a path that does not exist is an error. It was looked up on the Hugging Face Hub.
- `forebay.capabilities().version` has the spelling of `forebay.__version__`, such as `0.1.0rc4`.
- Bad input to `forebay.index` and `forebay.ingest` is an error that names the file, with the line of a JSONL file: an
  empty CSV, a file of another format, a file cut short. A tar file cut inside a member was indexed up to there. A name
  that nothing in the input has (`fields=`, `features=`, `scalars=`, `key=`, `keys=`, `blobs=`, `column=`, `split=`) is an
  error that lists the names there are, and so is an input without rows.
- `forebay.ingest.images` writes only the files that are images, by their headers, and warns about the others; an empty
  or unreadable file was a row that failed when read. It also searches the directories below a class's, records the size
  of every image format rather than of JPEG only, and writes the class names as `class`, as `forebay.index.files` does. A
  directory without images is no class. `forebay.ingest.video` finds the audio files in a directory too.
- `forebay.index.files`, `lines` and `tfrecord` refuse a directory and name a pattern for its files. A directory was one
  row.
- The functions of `forebay.ingest` take `overwrite=`, which is `False`: a dataset already at `dataset_dir` is a
  `FileExistsError`, as for `from_loader` and `forebay.writer`. They also refuse a directory that holds other files, and
  one that is, holds or is inside what they read. The files of a written dataset are named after the write:
  `data/part-<id>-00000.arrow`, and Megatron shards are in `data/tokens-<id>/`, no longer in the dataset's directory.
- `forebay.index.tokenize`, `from_loader`, `Chat` and `Preference` are in `forebay.ingest`. The rule is that
  `forebay.index` leaves the data where it is and writes a manifest, and `forebay.ingest` writes a new dataset.
- Nothing that Python code imports is in `forebay.tools`, which is gone. The indexers are in the package `forebay.index`
  under the names they had there. `forebay.tools.plan_report.compare` is `forebay.quality.compare`, and
  `forebay.tools.plan_metrics.Across` and `Window` are in `forebay.quality`.
- Numbers are checked where they are given, by an error that names the argument: every probability of a transform or text
  op (`forebay.HFlip(p=50)` raises "HFlip(p=): from 0 to 1, not 50"), every number in a `forebay.Tuning`
  (`forebay.tuning.Loader(threads=0)` raises; settings where 0 means off or none still take it), and the types, shapes and
  encoder settings of a `forebay.writer` schema. An even `GaussianBlur(kernel_size=)` and a `ColorJitter(hue=)` above
  0.5 raise there too, and no longer at `.transform`.
- `forebay.ingest.volumes`, which was `forebay.tools.ingest_volumes.ingest`, reports its progress through
  `forebay.log` in place of `print`, and has no `verbose=`. Level debug has a line per case, and level info a count
  every minute and at the end.
- `forebay.prime(order=)` takes `forebay.priming.ByColumn("scene")` to group rows by a column, in place of the string
  `"scene"`. `None`, the default, keeps the dataset's order; `forebay.options.PrimeOrder` is gone, and a pipeline or a
  list of rows are passed as before. Numbers are ordered as numbers, where 10 came before 2, and the rows without a value
  (null or NaN) come last.
- No report prints itself. `Pipeline.explain()`, `check()` and `tradeoffs()` return their report without printing it,
  and have no `print_report=`: write `print(pipe.explain())`. `print` shows every report, those of `forebay.tune`,
  `forebay.prime` and `choose_gop` too, and `str(report)` is its text: `.text()` is gone. Table rows that
  `annotations.from_table` cannot match raise a Python warning, where they printed a line.
- Every exception to catch is in `forebay.errors`: `CheckFailed` (was in `forebay.check`), `VerifyFailed` (was in
  `forebay.priming`), `OverBudget` (was in `forebay.tuning`) and `KernelNotCached` (was in `forebay.kernels`), beside
  `StepFailed`, `TooManyFailures` and `ReadFailed`. `CheckFailed` is a `RuntimeError`, as the others are, and
  `CheckFailed` and `VerifyFailed` can be pickled.
- `forebay.writer.write` and `Writer.finish` return an `Indexed`, as `forebay.index.*` do: `.dataset` goes straight
  into `forebay.Plan`, and `.rows` is the number of rows they returned before.
- The clip views are `forebay.CenterView(short)` (was `CentreCrop`, one letter from the transform `CenterCrop`) and
  `forebay.ThreeViews(short)` (was `ThreeCrop`).
- Public names have US spelling: `forebay.Occlude(centered=)`, `batch["center"]` of a pipeline of
  boxes (`forebay.keys.PatchKey.CENTER`), its plan view's columns `center_d`, `center_h` and `center_w`, and the measure
  `plan.quality()["neighbors"]`. Each had `centre` or `neighbours`.
- Every indexer takes where to write first: `forebay.index.shards(manifest_dir, shards_dir)` and
  `forebay.index.lance(manifest_dir, lance_dir)`, which was `forebay.lance.index`. To keep the manifest beside the
  data, pass its directory twice. Their commands take the same two: `forebay index shards
  MANIFEST_DIR SHARDS_DIR`, `forebay index lance MANIFEST_DIR LANCE_DIR`.
- A relative path or pattern given to `forebay.index.files`, `tokens`, `lines`, `tfrecord` or
  `forebay.ingest.tokenize`, and a relative path in a file column of `index.table`, starts from `root_dir=` (was
  `files_dir=`, and `--root-dir` was `--files-dir`), or from the working directory without it. Listed paths started
  from `manifest_dir` in `index.files` and `index.table` (pass `root_dir=manifest_dir` for that), and patterns ignored
  `files_dir=`. Absolute paths and URLs ignore it. `ingest.tokenize` takes `root_dir=` too, and a pattern that matches
  nothing raises an error with the directory searched. Manifests are unchanged: they record absolute paths.
- Optional arguments of the declarations and of the data-in functions are given by name. A call takes by position only
  the arguments it needs, or its first when it needs none: `forebay.Plan(dataset, global_batch_size=256)`,
  `forebay.Clips(16, stride=4)`, `forebay.Tensor("depth", dtype=...)`, `forebay.prime(source, dataset_dir, columns=...)`.
  This covers `Plan`, `Dataset`, `Pack`, every source and unit, `Buckets`, `Budget`, `forebay.index.*`,
  `forebay.writer.*`, `forebay.prime`, `forebay.priming` and `forebay.gop.choose_gop`. `forebay.index.table(dir, rows)`
  and `forebay.writer.Tensor(dtype, shape)` also take their second.
- `Plan(...)` raises where it is built if `global_batch_size`, `seed`, `world_size` or `rank` is not a whole number, the
  seed is negative or `window` is not a `StorageWindow`; these failed at the first batch. `RandAugment(ops=)`,
  the `max_failures=`, `max_failure_rate=` and `tuning=` of every `to_*` method, `load_state_dict` and negative epochs,
  steps and positions are checked too. `pipe.epoch(e)` raises when it is called, not at its first batch. The messages
  for these, for what is not a transform and for a missing GPU say what to pass.
- Parameters are named in full: `heatmaps(heatmaps)`, `mixup(mixup)` and `mosaic(mosaic)` (were `hm`, `mx` and `m`),
  `dataset` for `ds` in `forebay.attributes`, `forebay.annotations` and `forebay.kinds`, and `source` for `x` in
  `forebay.row_keys` and `forebay.source_rows`. `Annotator.ds` is `Annotator.dataset`.
- A `Mixture` spreads each group's share evenly over the stream of samples, so every batch holds it to within a
  sample or two (16 of a batch of 64 for a quarter), for images, video and audio as for tokens. Each group goes
  through its rows in passes of its own. `Mixture(spread=forebay.Spread.RANDOM)` places the samples at random within
  each block of 4,096 instead. Row plans drew every batch at random, so batches held from 6 to 32 of 64 for a quarter;
  the same seed gives other batches than before, and states saved by earlier versions are refused (fingerprint
  format 3). A plan with a window, a rule or `batching=` keeps the shares over each epoch.
- `forebay.index.files` and `forebay.index.table` add a `duration` column for local audio files: the length they decode
  to. A FLAC file states it; other formats are decoded, MP3 at about 1,000 files a second on a Ryzen 5 3600. Spans,
  duration buckets and budgets plan by it, and audio indexed this way had none.
- Under `Spans(seconds=)` the plan draws each span's start from the sample's draw key and its row's `duration`, and
  `batch["start"]` delivers it, in samples. A decoder beside the audio is told the same span (`item.span` in Rust),
  and needs the `duration` column. The audio engine drew the start itself, from the decoded length, and delivered
  it nowhere, so another source could not cover the same span. The same seed gives other spans than before, and
  `Plan(draws=)` applies to them.
- `forebay.Tensor(column, decoder=)` refuses the options it ignored (`pad=`, `dtype=`, `shape=` and the others but
  `name=`). Several columns can be read by one decoder, and one column by several decoders under other names: each
  source's outputs take its own name. Two columns of one decoder stopped the loop.
- In Rust, `forebay_source::decoder`'s types are `#[non_exhaustive]`: build a registration with `Registration::new`
  and an item with `Item::new`, and give matches on `Codec`, `DType`, `Value` and `DecodeError` a catch-all arm.
  `Spec::float` reads a number option.
- `forebay.index.union(manifest_dir, datasets, names=)` joins datasets, and returns an `Indexed` like the other indexers:
  `forebay.Plan(forebay.index.union(...).dataset)`. It was `forebay.tools.union.union`, which returned the manifest's path.
- `.transform` on a single image column runs in the engine on the GPU path, on a Rust thread of its own, and Python receives
  finished batches. With 32 images of 80x80 a batch, a loop runs at 4,800 steps/s instead of 2,200 (Ryzen 5 3600, RTX 2060
  SUPER). The batches are the same.
- `.mixup` and `.kernel` stages that directly follow `.transform` on a single image column run on that thread too. With 32
  images of 64x64 a batch and one kernel, a loop runs at 4,100 steps/s instead of 1,770 (same machine).
- These stages run there for several image columns, and for images beside `forebay.Tensor` columns of a fixed shape, such
  as masks, depth maps and points that follow the image. With 32 images of 64x64, a mask and a depth map a batch, a loop
  runs at 1,550 steps/s instead of 1,070 (same machine). `.heatmaps` runs there too,
  and so do the stages after `forebay.ResizeShortestEdge`.
- `.mosaic` runs there as well, for boxes and classes the dataset stores (`forebay.Tensor(..., pad=n)`) beside one image
  column, and so do the other stages that move or read padded lists. With 16 images of 320x320 and up to 20 boxes each, a
  loop runs at 1,050 steps/s instead of 390 (same machine).
- Batches of images, tokens and fixed-shape tensors with no stages are finished on that thread too, and
  `forebay.Normalize` on `forebay.Pixels` runs there.
- `forebay.tuning.Pools(gpu_pool_mb=)` keeps the volume chunks that patches decompress on the GPU in VRAM, and later
  patches are cut from them there. For `forebay.Tensor` columns stored raw it keeps every row there, when they fit, and
  each batch is gathered on the GPU. `forebay.tune` tries both.
- Small `forebay.Tensor` items (up to 32 KiB a row) are read a batch at a time and uploaded with one copy per column.
- `forebay.Normalize` takes `forebay.Tensor` image columns of any number of channels, such as grayscale arrays.
- A batch's small GPU buffers are used again instead of allocated and freed. With MNIST's 28x28 arrays, 64 a batch, a loop
  runs at 10,600 steps/s, and at 12,700 from the GPU pool (same machine).
- FLAC files are decoded by forebay's own decoder: LibriSpeech at 6,700 times real time on one core, against 4,900 for
  libFLAC (Ryzen 5 3600). The samples are the same.
- Reads that a closing pipeline cuts off are no longer logged as failed samples.
- Datasets of videos must be indexed again: the media index records each video's rotation, bit depth and chroma. A dataset
  indexed by an earlier version fails with a message that says so.
- A video with a rotation in its display matrix, as phones write, is delivered upright, and its `width` and `height` are
  the upright frame's. It was delivered on its side.
- `forebay.index.files` and `forebay.index.table` no longer stop at a video they cannot read: they warn, naming such files
  and those no decoder takes (10-bit, 4:2:2), and raise when that is all of them. A video with another extension no longer
  leaves its whole column without an index.
- `Normalize` on a CPU pipeline is looked up in a table when no other transform changes the pixels, with the same output.
- Videos are indexed on all cores: 400 OpenVid files in 0.33 s, against 2.5 s, on a Ryzen 5 3600.
- Several cameras of a row show the same moment when their videos differ in length or keyframes: each clip's start is drawn
  on the first camera's video. Each camera drew it on its own, so a video one frame shorter put half the clips one frame
  apart.
- Videos trimmed without re-encoding (`ffmpeg -ss ... -c copy`) no longer give clips that repeat one frame: the hidden frames
  before the cut are not counted. Index such videos again to correct their `frames` and `fps` columns.
- `forebay.Tensor(pad=n)` stops the run at a sample with more than `n` rows and says how many it has. Such samples were
  replaced by others, which left the most crowded images out of training.
- Damaged data does not stop a run, and never moves a sample in time. A sample is delivered whole or replaced whole, in
  every source:
    - A step whose every sample failed takes the batch of a step nearby under `OnFailure.REPLACE`. It raises `StepFailed`
      only when the eight steps on either side failed as well.
    - A local file whose size changed since the dataset was indexed costs its samples. It was read at its old offsets.
      Datasets indexed by earlier versions have no sizes to compare; index them again to have the check.
    - A token shard that cannot be read costs its windows, and `on_failure=` applies to them. It stopped the run.
    - Damaged audio fails: FLAC, MP3, Ogg, AAC and audio in Matroska were delivered without the damaged part, which moved
      the rest of the sound earlier. Damage that the video decoders report fails its clip.
    - A run stops when more than 10% of its newest samples failed, and warns at 1%. `max_failure_rate=` sets the limit,
      which had no default and was measured over the whole run.
- A store that is down for a while no longer costs samples. A read that fails is sent again for up to 30 minutes, or two
  if the store has not answered any read yet, and then the loop raises `ReadFailed`.
- `batch["label"]` is delivered only when the pipeline reads it: add `forebay.Fields("label")` beside the image or video
  source. It has the type `Fields` delivers (a float label keeps its fraction); the label
  image and video batches always held was cast to int64, and was -1 for a dataset without one.
- An image column read with `role=forebay.Role.MASK` is delivered as `(B, 1, H, W)` with the values its files store, in
  their type. It was 8-bit RGB: a palette PNG gave its colours instead of its class indices, and a 16-bit PNG its high
  bytes. Index masks with `[:, 0]` as before; for masks that store classes as colours, pass `pixels=forebay.Pixels()`.
  `forebay.prime` stores a palette mask's indices.
- A missing value of an integer column read by `forebay.Fields` is -1, not 0, which is often a class. A pipeline raises
  if the column's type cannot hold it.
- `to_torch(on_failure=forebay.OnFailure...)` replaces `failed_step=forebay.FailedStep...`, in every `to_*` method.
  `REPLACE` is `RAISE`, and `REPLACE_OR_ZERO` is `DELIVER`.
- An image or video that cannot be read is replaced by another sample of its batch, as one that cannot be decoded always
  was. The samples after it no longer move up, so every step holds its planned samples.
- A loop started in a `torch.distributed` group of several processes warns when its `Plan` was given no `world_size`,
  since every process then reads the same samples; `Pipeline.check()` reports it too. Pass `world_size=1` where that
  is intended.
- Token windows, and small tensors delivered to a GPU, load faster from local files in sandboxes that refuse
  non-blocking reads (gVisor, which Modal uses): short reads no longer go through a pool of threads there.

### Removed

- `forebay.Crop`, which no public function takes.
- `forebay.debug(log=)`: use `forebay.log.set_level(forebay.log.Level.DEBUG)`.
- `batch["skipped"]`: every failed sample is counted in `batch["failures"]`.
- `position` in `state_dict()`, `start_position=` of `batch_at`, and `start_step=` and `start_position=` of `item_at`: a step
  always starts at its planned position. A state saved by 0.1.0rc4 after a skipped sample resumes at its step's planned
  samples.
- `forebay.arrays.Library.zero_slots`, `forebay.keys.ImageKey.LABEL` and `forebay.keys.VideoKey.LABEL`.

### Fixed

- `forebay.priming.prime_for` resized a pipeline's images and left the points and boxes that belong to them
  (`belongs_to=`) at the old size, in silence: **a primed pipeline with such targets trained on wrong ones, so prime it
  again**. They now move with their image, and an image with followers that priming cannot resize keeps its own size. Masks
  stored as images were re-encoded in colour, so the primed pipeline failed.
- Decoding JPEGs on the GPU (`Jpeg.GPU`) no longer keeps the decode threads busy while they wait for a GPU that also trains
  a model: 11 CPU cores became 2.6 for a ResNet-18 on a desktop, at the same speed. JPEG 2000 and both video decoders wait
  the same way.
- The edge pixels of a cropped JPEG weigh the source pixels just past the crop, as they do for every other format and
  for nvJPEG. The CPU's JPEG decode left those pixels out, so the outer two pixels of a crop could be off by up to 30
  levels. Decoding them makes pipelines that are limited by JPEG decoding a few per cent slower.
- A `CenterCrop` larger than the resized image, or than the stored one, adds black borders as torchvision's does. It
  stretched the image to the crop, without a warning.
- A column name that the dataset does not store, a kernel input that the batch does not hold and `Normalize(0.5, 0.5)`
  raise errors that say what is wrong and which columns there are.
- The error for an image of a format that Forebay does not read names the format, such as BMP. It said "unsupported
  JPEG".
- Boxes, masks, points and an image's other targets follow `RandAugment`'s rotations, shears and translations. They
  stayed where they were while the image moved.
- Padded rows of a box column stay zero when the image is flipped or moved.
- A `Python` function whose results differ in shape or keys raises an error that names the entry and the sample.
- A file that is not audio no longer fills the log with a line for each packet its parser tried.
- `where=` takes a column named like a Python keyword, such as the `class` column of a folder dataset: `where="class == 'cat'"`.
- A second pass over one pipeline with `weights=`, a batch rule or a window runs as fast as the first. It composed the
  epoch's plan again for every batch: 6 batches/s instead of 46 with `Balance` and `PerBatch` on 500 classes.
- `forebay.index.lance` reads blob columns with nulls, as empty values, and names a blob column of an older kind that it
  cannot read. Both failed with an error of pyarrow's or a `KeyError`.
- A CSV file that starts with a byte order mark, as Excel writes, had it in its first column's name.
- `forebay.index.union` gave datasets with different class names overlapping labels, so `Dataset.classes` named rows wrongly.
  Labels with class names are numbered again by the joined names. Labels with names beside labels without raise an error.
- One file that is not an image, in a column of images, left every image without `width` and `height`, and damaged images
  without a warning.
- `Dataset.classes` says that labels stored as text have no numbers, where it said that they are numbers without names.
- CMYK JPEG images are decoded, on the CPU. They failed with `Unsupported color conversion request`.
- `forebay.ingest.video` takes WAV, MP3, AAC and Ogg files with the FFmpeg of the wheels, which could not open them.
- `forebay.ingest.video(transcode_audio=)` failed on a QuickTime file with `forebay.Codec.FLAC`, and on a file without video,
  and so did `gop=`. Temporary files are deleted when an encode fails or the command is terminated.
- `forebay calibrate` compiles the GPU kernels it uses, and says so when it cannot or there is no GPU. It failed with a
  CUDA error on a build without prebuilt kernels.
- Replacing a dataset wrote over its files before the new manifest was there, so an interrupted replace, or a job reading
  the dataset, got the wrong bytes. The new files have names of their own, and the old ones are deleted after the new
  manifest is published. `Dataset.prune` deletes what a killed write left, once it is a day old.
- `Dataset.prune` deleted files indexed in place when they were in a directory named `data` beside the manifest.
- `forebay.prime` of a dataset without a column of media, tensors or bytes says that there is nothing to prime, and
  `columns=` names a column it cannot copy, where they failed with `a row outside the source` and a `KeyError`.
- `import forebay` reaches every documented submodule: `forebay.check` raised `AttributeError` until it was imported by
  itself. `help(forebay.Pipeline)` shows `*sources`, and type checkers refuse a source
  that is not one. `dir(forebay)` lists `check`, `explain`, `kernels`, `plan_view`, `random`, `sources`, `sql`,
  `tradeoffs` and `units`, and no longer `heatmap`, `mixup`, `mosaic` and `randaugment`, which still work.
- `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=))` takes the SmolVLM and Idefics3 processors of transformers
  versions that hold an image size as a `SizeDict`; it refused them as unsupported.
- `forebay.text.Tokenizer` and `forebay.ingest.tokenize` read the `tokenizer.json` that version 1.0 of the `tokenizers`
  library writes (format version 2.0), and still read the earlier format. They refused such files with a parse error.
- `forebay.writer.Audio(rate)` writes FLAC, its default, with the published wheels: their FFmpeg could not open a FLAC
  file, and the write failed with "Invalid data found when processing input". An MPEG-TS video is named with how to
  rewrite it, instead of that error.
- A video in MPEG-TS, which stores packets in pieces, was delivered with damaged pictures. Indexing names such files
  and leaves them out: rewrite them as MP4 without re-encoding (`ffmpeg -i in.ts -c copy out.mp4`).
- Closing a video loop while the GPU was behind could free a batch that a decoder was still writing, which stopped the
  process's GPU work with `CUDA_ERROR_ILLEGAL_ADDRESS`. 0.1.0rc4 is affected.
- A video batch that did not fit in GPU memory stopped the loop with only "engine stopped". The error names the size, and
  `forebay.tune` counts it as a setting that does not fit.
- Each NVDEC session kept a blank clip in GPU memory, 400 MB for 145 frames of 720p. It is gone.
- `Plan(rows=)` with few rows of a large dataset, which priming uses to compare pixels, no longer warns about a `where=`
  that nobody gave.
- In a container with a memory limit, forebay counted the page cache as used memory. After a loop had read its files,
  `forebay.tune` stopped for lack of memory, and the cache and priming advice assumed a machine with almost none free.
- A batch kept after its loop ended could, rarely, crash the process when it was freed, if a kernel or another GPU
  stage had read one of its columns and the batch was not PyTorch's (`.to_dlpack`). 0.1.0rc4 is affected.
- A `forebay.Python(on_error=forebay.OnError.REPLACE)` function that failed while the loop stopped could keep its sample in
  memory until Python's garbage collector ran.
- `forebay.Image(jpeg2000=forebay.Jpeg2000.GPU)` could deliver wrong pixels: a decode thread started an image on the GPU
  before the last one was done. In a test of small lossless images, 6 batches in 10 had wrong ones. Batches decoded this
  way with 0.1.0rc4 are suspect; the default, `Jpeg2000.CPU`, was not affected.
- `pipe.view(shuffle=)`, `tradeoffs()` and the plan report ignored `shuffle=` for pipelines whose source is not
  `forebay.Image`.
- `forebay.index.files` and `forebay.index.table` keep going at a file that does not exist: they warn with the count and the
  first names, keep its row and raise only when no file exists. They stopped at the first one.
- One damaged image no longer drops `width` and `height` for the whole dataset. Its row records 0 x 0, `where="width > 0"`
  leaves it out, and `pipe.check()` reports it.
- `Dataset.classes` works for a dataset made from a table with a `label` column of names.
- The HTML plan report (`forebay.tools.plan_report`) called the pipeline's own plan "global shuffle" whatever its order was.
  It is now "your plan", beside a real global shuffle and the plan's quality.
- `where="label != -1"` keeps the labelled rows, as the code of a missing value is -1. It kept every row.
- `pipe.explain()` and the plan report took a dataset of few classes stored sorted by class for one in random order, and
  suggested runs or blocks for it.
- The message for a missing nvJPEG names the current package, `nvidia-nvjpeg`.
- `VideoDecode.HYBRID` and `AUTO` send to the CPU the videos the GPU's NVDEC does not take for their frame size or chroma
  (HEVC under 144 pixels, H.264 4:4:4 on many GPUs). They failed when NVDEC got them, a different set in each run.
- An audio clip longer than its plan's `Budget(seconds=)` is a step of its own, as documented; it ended the loop with
  `engine stopped`. A loop warns when an audio file is longer than its row's `duration`, to which it is cut.
- A pipeline of `forebay.Python`, `forebay.Bytes` or `Tensor(decoder=)` planned its epochs with a second reader, whose
  512 MB of read buffers (and, for a remote dataset, second disk cache) nothing used. An error raised by a
  `forebay.Python` function, replaced or not, kept the loop's read buffers until Python's garbage collector ran.
- `forebay.Fields(rows=RowOffsets(...))` on the pipeline `prime_for` returns read another row's neighbours, in silence: the
  copy's rows are in another order than the source's. Data primed before this is correct; only the values delivered beside it
  were wrong.
- `prime_for` accepts a pipeline whose image column is not named `image`. It wrote the whole copy, then failed with a
  `KeyError` and withdrew it.
- A token loop on a busy GPU no longer stops for ever. When every upload buffer was still being copied to the GPU, the
  loop waited for a batch that needed one of those buffers.
- A TIFF whose channels are stored in planes is read; one such file made a loop wait for ever. A crash in a decoder fails
  its sample instead of stopping the loop.
- `pipe.epoch(e)` raises when `Last.DROP` leaves the epoch without a batch, as `for step, batch in pipe` does, and warns
  when `e` ended before the state given to `load_state_dict`. It yielded nothing, or repeated the epoch, in silence.
- `pipe.check()` works on a dataset whose `label` has fractions, a `.map` function that returns None raises a message that
  names it, and `forebay.index` explains swapped arguments and a `.bin` file without its `.idx`.
- An AVI file whose B-frames have no display order is refused when it is indexed. Its frames came out in decode order.
- The failures of every engine reach the log, images included.
- Reading more local files than forebay keeps open (at most 4,096) opened them one at a time. Files open concurrently,
  which matters most for folders of many files on a network filesystem.
- The first batch of a large dataset hashed every row's key, although the manifest records the digest; the recorded one
  is used. The fingerprint of a dataset without a key column identifies its data again, so a state saved by 0.1.0rc4
  over such a dataset is refused as another dataset's.
- `StorageWindow(pool_mb=)` larger than a local dataset is capped near the dataset's size again: a 1 GiB pool over an 84 MB
  dataset held 4.4 GB.
- `forebay.index.table` refuses a column whose rows hold nested lists or 2-D arrays, such as boxes, which it stored
  corrupted.
- Iterating or indexing a `Dataset` with a column of lists returns each row's list; it raised.
- Reading some columns of a dataset's tables no longer fails when they are not its first columns.
- An HTTP error from a store is classified by its status code. An object whose name contained `403` or `503` could be taken
  for a refused or a throttled read.
- An image, audio or box pipeline whose reads all fail raises with the reads' error, not `engine stopped`.

## [0.1.0rc4] - 2026-12-21

### Added

- `forebay.index.table(rows=)` takes any table with the Arrow stream interface (`__arrow_c_stream__`): a pandas
  (2.2 or later) or polars DataFrame, a pyarrow Table, a DuckDB result. Its columns are read in Rust, as typed, with
  nulls kept; a polars categorical column is a category like a pandas one.
- `to_torch(failed_step=forebay.FailedStep.DELIVER)` (and the same argument of the other `to_*` methods) adds
  `batch["valid"]` (`forebay.keys.Meta.VALID`) to every batch: one bool per sample, on the output device like the
  label, False for each sample of a step delivered zeroed because every sample of it failed. Mask the loss with it. Pipelines without
  `DELIVER` have no `valid` key, and a column or field named `valid` is reserved only with `DELIVER`.
- `forebay.trace` records the planner (`plan.group`, `plan.window.*`, `plan.media.*`), the plan shared by several
  sources (`feed.tap.wait`, `feed.tap.plan`), the join of several sources (`join.wait` per source, `join.settle`,
  `join.resolve`, `join.lock`, `join.export`) and Python's work on each batch (`python.batch`, `python.per_step`,
  `python.join.merge`, `python.lists.gather`, `python.media.step`, `python.export`) beside the sources' spans; Nsight
  Systems shows the engine's as NVTX ranges. With no trace and no Nsight a span costs one atomic load.
- `forebay.Codec.VOLUME` and `forebay.Codec.ZARR` mark chunked arrays: `forebay.tools.ingest_volumes` records
  `VOLUME` for a volume's `image` and `label`, and `forebay.index.zarr` records `ZARR` for the array it indexes.
  A `.tensor` of such a column beside `.patches` or `.windows` is each box's (or window's) piece of the array, cut by
  the same engine; other tensor columns are read whole per row. Ingest volumes and index Zarr stores again to record
  the kinds.
- `Pipeline.video` decodes MPEG-4 Part 2, VP8 and VP9 videos on the CPU threads, as FFmpeg decodes them: index them
  again (`forebay.index.*`) to record their codec. With `decode=forebay.VideoDecode.AUTO` or `HYBRID` on a GPU, the
  clips of a codec the GPU's NVDEC lacks (these three, and AV1 before Ampere) go to the CPU threads, and the rest
  to NVDEC and the CPU threads as before. `decode=NVDEC` raises at the first clip NVDEC does not decode, and a
  video in a codec forebay does not decode raises in every mode (it was skipped), naming the row and what to do.
- `Pipeline.video(buckets=)` works with several video columns (cameras): every camera of a clip is batched at the
  first camera's bucket of it (the one nearest the first camera's aspect ratio, or `bucket_of=`), so each step holds
  one bucket in every camera. Give `buckets=` and `bucket_of=` on the first `.video()` only.
- `forebay.index.table` indexes a video column with empty rows (`None`): a dataset of image rows and video rows
  keeps each video's planner columns (`frames`, `fps`, `width`, `height`, `duration`) on its own rows and the table's
  values on the others.
- `Pipeline.audio` combines with the image, tensor, decoded and raw byte columns of its rows (`.image`,
  `.tensor`, `.lane`, `.raw_bytes`), and audio windows (`.audio(seconds=)`) with their rows' tensor, decoded and
  raw byte columns: a clip that fails is replaced, whole, in every source at once, on the CPU or the GPU. Beside
  other sources, audio batches a fixed number of clips per step (no `buckets=`, `budget=` or storage window).
  Unstable until 0.1.
- `Pipeline.patches` and `Pipeline.windows` combine with the tensor and raw byte columns of their rows (`.tensor`,
  `.raw_bytes`, and `.lane` beside patches): each source reads every box's row, a failed box is replaced in every
  source at once, and the fields come with every batch, on the CPU or the GPU. Unstable until 0.1.
- `to_torch(failed_step=)` (and `to_jax`, `to_dlpack`, `to_numpy`) chooses what a step whose every real sample failed
  does: `forebay.FailedStep.RAISE` (the default) raises, and `forebay.FailedStep.DELIVER` delivers the step with each
  failed sample's payload zeroed (ragged outputs empty, patches the pad value) and its planned identity (`row`,
  `position`, `epoch`, `draw`, `label`, fields), counted in `batch["failures"]`. Every lane and join applies it
  natively; beside other lanes a step is lost when no sample survived in every lane. The step count, resume and
  the plan fingerprint are unchanged.
- `Pipeline.lane(forebay.Decoder(name, column=, options=))` decodes a blob column with a decoder linked into
  forebay's build, on the engine's threads, with planned reads, whole-example replacement of corrupt samples, resume,
  `item_at` and `batch_at`. A decoder declares fixed, ragged and nullable outputs; a ragged output arrives as its rows
  end to end beside `forebay.keys.offsets_of(name)` (`B + 1` offsets) and `forebay.keys.length_of(name)`.
  `forebay.Decoder.available()` lists the build's decoders: `pointcloud` (binary little-endian PLY, ragged float32
  points) and `npy` (raw rows, the first axis ragged, as the column's kind gives them: `.npy` files indexed by
  `forebay.index.files` or `forebay.index.table`, or a `forebay.writer.Tensor(dtype, (None, ...))` column; no
  options). A decoder gets its column's kind from the dataset's manifest. A decode lane joins image, tensor and
  raw byte columns of the same rows, on the CPU or the GPU. Unstable until 0.1.
- The guide "Writing a lane for a new data type" shows how to add a decoder: the `CpuDecoder` trait of the
  `forebay-source` crate (forebay's neutral source interface), with the `forebay-pointcloud` crate as the worked
  example. Unstable until 0.1.
- `.fields(name)` delivers a column of lists of numbers (a recommender's item history) ragged: the samples' lists
  end to end in their stored dtype, beside `forebay.keys.offsets_of(name)` and `forebay.keys.length_of(name)`, with
  every lane. The lanes gather them natively with the batch, on the output device, after any replacement; a
  partial batch's padding samples hold empty lists.
- `forebay.index.tokenize(column=forebay.index.Preference(prompt, chosen, rejected))` tokenizes preference pairs
  for DPO or ORPO, as text or chat messages, with the ids TRL's `DPOTrainer` makes, into one table row per pair:
  each side's ids and a loss mask that masks the prompt. `.fields(*forebay.index.Preference.COLUMNS)` delivers both
  sides of a pair in the same slot. The language-models guide maps a batch to `DPOTrainer`'s inputs and checks it
  against TRL's `DataCollatorForPreference`.
- `forebay.index.tokenize(column=forebay.index.Chat(images="images"))` tokenizes conversations with images for a
  vision-language model, with its processor: each image placeholder becomes the ids the processor gives an image of
  that size, and each conversation is one table row with its ids, an assistant-only loss mask, each image's first id
  and frame count, and the images. `Chat(max_length=)` cuts a conversation at its end and never through an image (an
  image the cut would split is left out with its pixels). The `image_tiles` decoder
  (`forebay.Decoder("image_tiles", column=forebay.index.Chat.IMAGES)`) makes the processor's resized and tiled pixels
  on the engine's threads, for Idefics3-family processors (SmolVLM, Idefics3); a corrupt image replaces its whole
  conversation. The language-models guide checks a batch against TRL's `DataCollatorForVisionLanguageModeling`.
- `forebay.index.zarr(manifest_dir, store_dir, array, forebay.Window(dims=, stride=))` indexes a local Zarr v3 array in place
  as windows over named dimensions, one dataset row per window with its origin as fields, and records the chunk
  grid, codecs and each chunk's size. `Pipeline.windows()` reads them on the engine's threads: each step reads a
  chunk once however many of its windows overlap it, decodes Zstandard and Blosc (LZ4, LZ4HC, Zstandard; byte or no
  shuffle) chunks, and cuts the windows; `forebay.tuning.Pools(decoded_pool_mb=)` keeps decoded chunks for later
  steps. Other codecs and sharded arrays are refused at index time. A corrupt chunk replaces its windows whole.
  `pipe.explain()` reports chunks overlapped, read and reused per window. The guide "Chunked arrays" compares it with
  xarray and dask (`bench/zarr/windows.py`). Unstable until 0.1.
- `forebay.index.table(..., file_columns={})` indexes a table of values alone, such as a recommender's interactions in a
  Parquet file, for `.fields()`.
- The "Coming from torch DataLoader" guide helps decide whether to switch: what a planned loader knows before each
  step (a traced batch with its byte ranges and merged requests), a first step and a stopping point for each kind of
  existing loader, the payback of a one-time conversion, and a route for fine-tuning language models. It measures a
  torch `DataLoader` at 0 to 8 workers against forebay on two zoo workloads (throughput, the trainer's wait, memory
  across the worker processes, batches by worker count, resume) with `bench/migrate/workers.py`.
- `.tokens(document_order=forebay.DocumentOrder.SHUFFLED)` shuffles each source's documents every epoch before the
  windows are cut, as Megatron-LM does, so the documents that share a window change from epoch to epoch. The order
  follows from the seed, the source and its epoch: resume, `item_at`, ranks, mixtures, `Plan(rows=)` and every
  shuffle and `last` work as before. `DocumentOrder.STORAGE`, the default, keeps the windows of the stored stream.
- `pipe.token_budget(tokens)` previews a training-token budget before training: the fewest steps whose delivered
  samples hold at least `tokens` (across epoch boundaries, with `Last.PARTIAL`'s short last steps counted as
  delivered), its epochs, and each source's samples, tokens, share and passes over its own data; with
  `loss_mask=True`, each source's supervised targets too (`forebay.token_budget.TokenBudget`).
  `token_budget(tokens, epochs=n)` counts a run of `n` epochs and reports the tokens they lack as `shortfall`.
- `pipe.explain()` on a `.tokens(loss_mask=True)` pipeline reports the supervised targets delivered, their share of
  the target slots, and with a `Mixture` the same per source.
- The training-frameworks guide has tested examples for Hugging Face causal LMs: a plain loop, the Transformers
  `Trainer` and TRL's `SFTTrainer`, each checked against an explicit cross-entropy of forebay's targets (with
  `shift_labels`, the `Trainer`'s `num_items_in_batch` and packed documents). The `integrate-trainer` skill points
  at them.
- The Claude Code plugin's `integrate-trainer` skill wires a forebay pipeline into an existing trainer (a plain
  loop, Lightning, Fabric, Accelerate, the Transformers `Trainer`, TRL, FSDP, DeepSpeed, Megatron-style loops,
  Keras, JAX) and checks sharding, resume, evaluation coverage and devices on one and two ranks.
- `forebay.index.tokenize(column=forebay.index.Chat("messages", template))` tokenizes a column of chat
  conversations (`{"role": ..., "content": ...}` messages) through the tokenizer's chat template, rendered with
  transformers, with a loss mask that counts only the assistant turns and their end-of-turn tokens, as TRL's
  `assistant_only_loss` does. A template with `{% generation %}` markers masks with transformers'
  `return_assistant_tokens_mask`, and one without them by rendering each conversation's prefixes. The command
  takes `--chat`.
- `pipe.check()` on a `.tokens(packing=forebay.DocumentPacking(...), loss_mask=True)` pipeline counts the documents
  that are longer than a sample and cut, and warns about those that lose every supervised target to the cut (a
  long prompt that pushes the whole answer past it).
- `forebay.Pipeline(plan).fields(...)` without another lane delivers the planned rows' attributes as the batch,
  with `row`, `position`, `epoch` and `draw`, and reads no blob: a loader of table columns alone. It holds no read
  buffers, window reads or disk cache, so it runs on a dataset whose media are gone and fetches nothing from a
  remote one.
- `forebay.writer.Category()` and `forebay.writer.Text()` declare a string column's role in a `Writer` or
  `forebay.index.from_loader` schema: a category is an attribute (for `Plan(where=)`, weights and
  `Pipeline.fields`) however many of its values differ, and text stays text however often its values repeat. A
  plain `str` column is still a category when at most half its values differ, and text otherwise.
- `forebay.writer.Video(fps=, gop=, crf=, ...)` and `forebay.writer.Audio(rate, codec=)` write video and audio from
  arrays, in a `Writer` and `forebay.index.from_loader`. A video value is a uint8 array `(frames, height, width, 3)`,
  encoded to H.264 MP4 with a keyframe grid of `gop` seconds (one second by default), by libx264 in the `ffmpeg`
  program (frames on its standard input) or, with `encoder=forebay.options.Encoder.NVENC`, by NVENC in-process
  (frames converted to YUV 4:2:0, `crf` as its constant-quality level).
  The dataset gets each video's media index and frame size, and `duration_s`, `fps`, `frames` and
  `video_codec` for the first video column, so `Pipeline.video(column=)` reads it, several cameras included. An
  audio value is an int16 or float32 array `(samples,)` or `(channels, samples)`, encoded losslessly as FLAC (or as
  AAC), with a `duration` column for `Pipeline.audio`.
- `forebay.index.from_loader` writes volumes and token streams: an `image` `writer.Volume()` and a `label`
  `writer.Volume(label=True)` make a volume dataset for `.patches`, and a `writer.Tokens(dtype)` column (with a
  `writer.LossMask()`) makes Megatron shards, indexed for `.tokens`. `forebay.tools.ingest_volumes.ingest` streams its
  cases (one batch of volumes in memory) and takes `verbose=`.
- `forebay.writer` records the size of every PNG, JPEG or FBZC image column and every video column: `width` and
  `height` when the schema has one such column (as `forebay.index.files` does), else `<column>_width` and
  `<column>_height` for each, so a schema may hold image and video columns together. The image and video lanes,
  `UnitTable.multiview(column=)`, aspect buckets, short-edge canvases, the stored-size check and `forebay.prime`
  find a column's sizes in `<column>_width` / `<column>_height` first, then in `width` / `height`. The image lane
  reads written images of one size without a sizing transform.
- `forebay.writer.Tensor(dtype, shape, codec=forebay.Codec.FBZC)` stores a tensor column as chunked lossless zstd
  blobs (byte-shuffled for multi-byte dtypes). `Pipeline.tensor` reads it transparently, decoding on the tensor
  lane's CPU threads, or on the GPU with nvCOMP (`Pipeline.tensor(decompress=forebay.Decompress.AUTO / GPU / CPU)`,
  as `Pipeline.image` and `Pipeline.patches`). The CPU decoders run on `Loader(threads=)` threads, and a window plan's
  items decode concurrently. Tensors attached to video must stay raw.
- `Pipeline.raw_bytes(*columns)` delivers blob columns as `batch[column]`, a list of `bytes` per batch, for a
  `.map` that decodes data no lane reads. Alone, or beside image, tensor and decode lanes, which deliver the same
  samples; an unreadable item is replaced, whole, by another sample of its batch.
- `forebay.index.from_loader(dataset, loader, schema)` writes an existing loader's samples (a map-style dataset or
  an iterable, dicts or named tuples) to a forebay dataset under a schema, after checking the first samples for
  randomness: a sample read twice (an iterable read from the start twice) must give the same values, and the
  error names the global generators that moved. `forebay.writer.Tensor(dtype, shape)` (raw arrays, `None` for a
  ragged dimension) and `forebay.writer.Image(codec)` (PNG, or JPEG, encoded in Rust) are column types of the
  writer too, which record their kinds.
- `.python(fn, worker_init=)`: called once per worker thread with a `forebay.python_stage.Worker` (`id`,
  `count`), like a torch DataLoader's `worker_init_fn`; its return value is `fn`'s second argument on that thread,
  for objects each thread must own (an Albumentations `Compose` reseeded per sample).
- `forebay.random.Random(batch["draw"])` (or a sample's `draw`) draws per-sample random numbers that repeat on
  any machine, thread count or rank layout, after a resume and in `item_at`: `uniform`, `normal`, `integers`,
  `choice`, `permutation`, and for other libraries `seed()`, `numpy()`, `torch()`, `jax()` and `seeded()` (the
  global generators, under a lock, restored after). The "Randomness" concepts page explains the draw key and the
  rules for your own code.
- `forebay.keys` lists every key forebay writes into batches: `Meta` (row, position, epoch, draw, failures,
  skipped) and each lane's keys (`ImageKey`, `VideoKey`, `AudioKey`, `PatchKey`, `TokenKey`, `SampleKey`). A
  dataset column, `.fields(...)` name or stage output with one of a pipeline's keys is refused when the pipeline is
  built, where it used to overwrite forebay's value (or be overwritten) silently, and a `.map` that removes or
  replaces one fails on its first batch.
- Language-model pretraining: `Pipeline.tokens(seq_len)` delivers int64 `(B, seq_len + 1)` windows of a tokenized
  corpus, and `forebay.index.tokens` indexes Megatron `.bin`/`.idx`, NumPy `.npy`, datatrove `.ds` and raw token
  arrays in place. `Plan(shuffle=forebay.Blocks(block, window))` reads `block` windows at once and shuffles them
  within `window` blocks, and `Plan(weights=forebay.Mixture(...))` blends corpora by proportion.
  `.tokens(documents=forebay.Documents(...))` adds document boundaries (`cu_seqlens` and `max_seqlen`,
  `segment_ids`, `position_ids`) from the Megatron and datatrove indexes, file ends and an EOS id, and
  `.tokens(fim=forebay.FIM(...))` applies fill-in-the-middle. `forebay.index.tokenize` encodes JSONL, Parquet
  and text files with any Hugging Face tokenizer into Megatron shards, with loss masks for prompt / response
  records, and `.tokens(loss_mask=True)` delivers them. `.tokens(packing=forebay.DocumentPacking(pad_id))`
  packs whole documents into each sample for fine-tuning. Ids arrive as int64 (`dtype=forebay.DType.INT32` for
  half the bytes). With `Documents(eos=)`, `loss_mask` gives 0 where the input is the end-of-document id, as
  Megatron's `--eod-mask-loss`. See the "Language models" guide, which compares
  forebay with nanoGPT, Megatron-Core, LitData and Mosaic Streaming (`bench/tokens/`).
- Wheels for free-threaded CPython 3.14t and 3.15t. Importing forebay keeps the GIL off, and `.python` functions
  run on all of the lane's threads at once.
- `tools/gpu_check.py` runs the GPU suite at a pull request's head commit and posts a signed report, which
  the `gpu-report` workflow turns into the commit status `gpu (self-reported)`.
- CPython 3.15: the abi3 wheels (one per platform, for CPython 3.12 and later) are tested on it.
- The `cu12` and `cu13` extras install nvJPEG2000 and nvTIFF too, for `forebay.Jpeg2000.GPU` and
  `forebay.Tiff.GPU`.
- `.image(tiff=forebay.Tiff.GPU)` decodes TIFF with nvTIFF (`nvidia-nvtiff-cu13`; deflate with
  `nvidia-libnvcomp-cu13`) in the same way. RTX 2060 SUPER, 16-bit: 2048 px single-band deflate 143 -> 232
  images/s, 1024 px 4-band LZW 88 -> 650.
- `.image(jpeg2000=forebay.Jpeg2000.GPU)` decodes JPEG 2000 with nvJPEG2000 (`nvidia-nvjpeg2k-cu13`), only a random
  resized crop's region, into the lane's pixels; other images fall back to the CPU decoder. RTX 2060 SUPER, 12
  threads: 1 MP RGB 60 -> 640 images/s, 512 px 16-bit grey 140 -> 320.
- `.image(pixels=forebay.Pixels(channels=, dtype=))` delivers images at their own depth and channels: `UINT8`,
  `UINT16` or `FLOAT32`, `[B, C, H, W]`, with `channels=None` read from the first image. Such images are decoded
  whole and cropped and resized at that layout on the GPU or CPU; they take the sizing transforms, `HFlip` and a
  per-channel `Normalize`.
- The image lane decodes WebP, TIFF and JPEG 2000 (`forebay.Codec.TIFF`, `forebay.Codec.JPEG2000`), detected per
  image like PNG and AVIF, as 8-bit RGB. `forebay.index.files` indexes `.webp`, `.tif`, `.tiff`, `.jp2`, `.j2k`
  and `.j2c` files with their sizes.
- `forebay.tuning.IO(cache_mb=, cache_store=, cache_dir=, cache_prefetch=)`: a local cache of a remote dataset's
  reads. Later epochs and later runs read the cached items from it instead of the store. When the dataset does not
  fit, the cache drops the items the plan reads furthest ahead, so it holds the ones needed soonest.
  `forebay.CacheStore` chooses where it keeps them: files on disk (`DISK`, the default), the process's memory
  (`RAM`), or files the tensor lane reads straight into GPU memory with GPUDirect Storage (`GPU_DIRECT`). While
  the lane's own reads leave the store idle, the cache fetches the items the plan reads next (`cache_prefetch`, on
  by default). Every lane uses it except image clips. Window plans keep each block's reads, and video keeps its
  clips' bytes in 1 MiB pieces of each video. The scheduler now looks each request up in its cache before merging
  nearby requests, so a cached item is found whatever it is merged with.
- `forebay.Epochs(pipe)`: a pipeline as a trainer's data loader, with no trainer imported. Each pass yields one
  epoch's batch dicts; `len()` is the epoch's steps (after a resume the whole epoch, or with
  `length=forebay.EpochLength.LEFT` the steps left); `set_epoch`, `state_dict` and `load_state_dict` as trainers
  call them; `advance=False` for evaluation sets. The
  Lightning and Transformers examples use it.
- `forebay.index.Template`: fields read from file paths (`"{class}/{session}/{frame:d}.jpg"`) as columns the plan can
  filter, weight and group by, one of them optionally the label (with `classes=` to share codes between splits).
  `index.files(fields_from_path=)`, `index.table(file_columns={c: File(fields_from_path=)})` and `index.shards(key=)`
  take one.
  `forebay.index.IMAGE_FOLDER` labels as torchvision's `ImageFolder` (the first directory below the root);
  `forebay.index.PARENT` by the directory each file sits in.
- `Plan(draws=forebay.Draws.PER_USE | PER_EPOCH | PER_ROW)` says which uses of a row draw the same crop, flip and
  augmentation parameters: every use afresh (the default), a row's repeats within an epoch exact, or a fixed
  augmentation per row. Batches carry each sample's draw key as `batch["draw"]`. With exact repeats the video GPU
  decoded pool keeps the clips the plan shows soonest, evicting by next use.
- `Pipeline.positions_of(row, epochs=)` gives the positions (absolute indices in the plan's stream) at which a
  dataset row is delivered, by inverting the plan's shuffle and weights; `Pipeline.item_at(position)` and
  `Pipeline.batch_at(step)` make the sample or the batch there as training will receive it. You can see how an
  example will be augmented wherever it appears, the last epoch included, before the run gets there. After failed
  reads, `batch_at(step, start_position=)` and `item_at(position, start_step=, start_position=)` start from a
  run's saved state and reproduce what it delivered.
- `Pipeline.resources()`: what a pipeline will hold while it trains, before it starts. It lists every allocation
  of every lane (read arenas, staging regions, output batches, decoded and window pools, the cache), where it lives
  (host, pinned host, GPU, disk), whether it is taken up front, and the setting that sizes it. The lanes report
  the sizes they allocate. The totals are compared with what the machine has free, with notes on what to change
  when a place is short. For a remote dataset it models the share of each later epoch a cache serves, or
  suggests one; `explain()` and `forebay.tune` suggest it too, and leave turning it on to you.
- `forebay.Dataset` has `len(ds)` (its rows), `ds.classes` (the class names in label order, as torchvision's
  `ImageFolder.classes`) and `ds[i]` (row `i`'s manifest record: its source, label and attributes).
- [Training frameworks](https://forebay.readthedocs.io/en/latest/guides/trainers/): a complete, tested script for
  PyTorch Lightning, Lightning Fabric, Accelerate, the Transformers `Trainer`, Keras 3 and JAX with Flax. Each
  shards with the plan's rank and saves the pipeline's position in the framework's checkpoint; the tests run
  them on two processes and resume them mid-run.
- `Pipeline.diversity()` measures how well a plan mixes its batches over windows spread through its first epochs
  and across its ranks, one window straddling each epoch boundary, against the plan's intended distribution: the
  lowest and median diversity, the groups a window held none of, and the steps between repeated uses of a row.
  `by=` measures any category attribute, such as a camera or source. `tradeoffs()` reports the median, the lowest
  window (`div.min`, which the Pareto set now uses) and the labels missing, and `PlanView.summary()` reports
  `labels_missing`. `prime_for`'s block read plan must keep its label diversity in every window, not on average.
- `Pipeline.batch_schema()` describes the batches a pipeline delivers, every stage included: each key's kind, type,
  dtype, shape and device, printed as a table. It reads one batch from an iterator of its own and leaves the
  pipeline's position and checkpoint state unchanged, so a recipe can be checked before training.
- `forebay.Dataset.prune(keep=1, min_age=1 day, dry_run=False)` deletes old manifest versions and what only they
  used: media files and label tables forebay wrote into the dataset, a finished prime's working files and stale
  version claims. Versions whose successor is younger than `min_age` stay, as a job may still read them; files
  indexed in place are never deleted.
- `forebay.index.files` and `forebay.index.table` record `width` and `height` for local JPEG, PNG and AVIF files,
  read from each file's header (150k ImageNet files in 12 s), so image batches report the crop box and flip each
  sample drew (`batch["crop"]`, `batch["flip"]`) without a hand-built table of sizes. Folders with an image whose
  header is not read (WebP) and remote files get no size columns.
- A Claude Code plugin with two skills, installed with `/plugin install forebay --marketplace patricksnape/forebay`:
  `convert-loader` turns an existing loader into a forebay pipeline and proves the two deliver the same data, and
  `optimize-loader` speeds a forebay pipeline up by measurement. `AGENTS.md` guides any coding agent, both for
  using forebay and for working on it. The [Coding agents](https://forebay.readthedocs.io/en/latest/guides/agents/)
  guide describes what each skill does, what it hands back and what to check.
- Masks, points, boxes, depth, flow and camera matrices follow the sizing transforms that run in the image
  decoder (`RandomResizedCrop`, `Resize`, `CenterCrop`, `ResizeShortestEdge` and the `HFlip` after them):
  each sample's crop and flip are applied to the targets right after decoding, on the GPU or the CPU. A mask
  read as an image column is sized in the decoder by nearest neighbour.
- `forebay.Interpolation.NEAREST`: the source pixel under each output pixel's centre, for masks and label maps.

### Changed

- A pipeline reads any number of columns of rows of different lengths unpadded (`forebay.Tensor(column)` of a
  `(None, ...)` kind, as values plus offsets) and any number of `forebay.Tensor(column, decoder=)` columns: each is
  decoded by an engine of its own, joined with the other sources, and a sample that fails in one is replaced in all.
  A graph's atoms and bonds, or speech features and their transcript, no longer need `pad=` on all but one.
- A pipeline that delivers fields alone takes each step's rows, positions, epochs and draws from the engine as arrays
  in one call and gathers its fields by them, instead of building a sample per row: about 3.5 times as many rows per
  second (Ryzen 5 3600, RTX 2060 SUPER).
- The wheel builds every crate at full optimisation (opt-level 3) instead of building the libraries off the data
  path for size: audio decoding is about 16% faster (Ryzen 5 3600, RTX 2060 SUPER), and the wheel is larger
  (about 37 MB instead of 24 MB compressed, before its bundled libraries).
- A `Kind`'s shape may vary on any axis: `forebay.writer.Tensor(dtype, (16, None, None, None))` writes each value
  at its own shape and records its lengths on the varying axes in columns `forebay.keys.dim_of(column, axis)`, and
  `forebay.Tensor(column)` under a plan that batches one shape per step (`Clips(frames=(...))` with
  `Buckets(batch=)`) reads each step's values at its key's shape, sized by those columns.
- The windows of a Zarr array are the plan's: `forebay.index.zarr(manifest_dir, store_dir, array)` indexes the array alone
  (one row, a column of kind `Kind(Codec.ZARR, dtype, shape)`), and `Plan(units=forebay.Grid(array, size=(...),
  stride=(...)))` cuts it into windows, sizes per axis in the order of the array's shape (`None`: the whole axis).
  Each window's origin is a column `origin_<axis>` (`forebay.Fields("origin_time")`, `where=`, `plan.view()`).
  `forebay.Window` and `index.zarr(window=)` are removed: index Zarr stores again.
- The plan owns the sample, and a pipeline is made from its plan and its sources:
  `forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))`. Everything that decides which samples exist and
  which piece of which row each one is moves into `forebay.Plan(dataset, ..., units=, batching=)`, and a source only
  decodes the piece the plan names. Upgrading:
  - Sources replace the builder methods: `.image()` -> `forebay.Image(column, ...)` (same decoder options,
    `select=forebay.Tiles(side)` for a vision-language model's tiles), `.video()` -> `forebay.Video(column,
    decode=, audio=forebay.ClipAudio(rate=, mono=, seconds=), manifest_path=)`, `.audio()` -> `forebay.Audio(column,
    rate=, mono=)`, `.tokens()` -> `forebay.Tokens(dtype=, documents=, fim=, loss_mask=)`, `.tensor()` and
    `.lane(forebay.Decoder(...))` -> `forebay.Tensor(column)` (its dtype and shape from the column's `Kind`; a column of
    rows of different lengths arrives as values plus offsets, `pad=n` pads it; `decoder=forebay.Decoder(name,
    options=)` for a format without a codec), `.patches()` and `.windows()` -> `forebay.Tensor` of a volume or Zarr
    column, `.fields()` -> `forebay.Fields(*names)`, `.raw_bytes()` -> `forebay.Bytes(*columns)`, `.python()` ->
    `forebay.Python(fn, ...)`, `.offsets()` -> `forebay.Fields(column, rows=forebay.RowOffsets(deltas, group=,
    order=))` of a dataset column, `.text()` -> `forebay.Text(column, *ops, tokenizer=, name=)` with the tokens at
    `forebay.keys.tokens_of(name)` (`out=` is gone: `name=` names both, and `Tuning(text=)` is keyed by the tokens'
    key). A follower declares its image on its source: `forebay.Tensor("mask", role=forebay.Role.MASK,
    belongs_to="image")`, and transforms move it without `targets=`. Each source checks the plan's unit when the
    pipeline is made, and raises naming the `units=` it needs.
  - Every source's `name=` is its batch key, and renames its derived keys (`_len`, `_offsets`, `_is_null`, `_is_pad`,
    `_tokens`, per-axis lengths, `<name>_<key>` camera copies) with it. The defaults: an `Image`, `Tensor`, `Text`,
    `Fields` or `Bytes` column's name, `"video"`, `"audio"` and `"tokens"`. Two sources of one batch key raise, so
    several cameras take names (`forebay.Video("side", name="side")`), and `columns=`, `belongs_to=` and `.map`
    functions see names. A decoder's tensor arrives under its source's name: `Tensor("cloud",
    decoder=forebay.Decoder("pointcloud"))` delivers `batch["cloud"]`, not `"points"`.
  - `Plan(units=)` says what one sample is: `forebay.Rows(within=, crop=, jitter=)` (the default; `within=` a region
    set, `crop=` a box as columns `<crop>_x0`, `_y0`, `_x1`, `_y1`), `forebay.Clips(frames, stride=, fps=, offsets=,
    spread=, whole=, align=, short=, per_row=, within=, tile=, cover=, crop=, views=, jitter=, at=, clamp=, group=,
    column=)` (the clip options of `.video()`, and frames stored as image rows with `group=`),
    `forebay.Spans(seconds=, max_seconds=)` (the audio window), `forebay.Boxes(size=, per_row=, centre=)` with
    `forebay.Anywhere()`, `forebay.Foreground(column, fraction=)` or `forebay.ByClass(column, weights=)` (for
    `.patches(samples=, pos=, neg=, ratios=)`; `pos=1, neg=1` is `fraction=0.5`) and `forebay.TokenWindows(n,
    packing=, order=)`. `forebay.Clips(within=)` replaces `Intervals`, `Clips(tile=forebay.Tile(seconds, stride,
    min_tail))` replaces `Segments` and `TimeWindows`, `Clips(cover=True)` replaces `UnitTable.chunks`, and
    `Clips(per_row=, align=forebay.Align.EVEN, views=forebay.ThreeCrop(short))` replaces `UnitTable.multiview`;
    hand-built `UnitTable` and `ClipUnits` tables become annotation sets (`from_table(start=, end=)`, or `box=` for
    regions) or columns of the dataset.
  - `Plan(batching=)` groups samples into batches: `forebay.Buckets(sizes=, of=, metric=)` replaces `buckets=` and
    `bucket_of=` of `.image()` and `.video()`, `forebay.Buckets(seconds=)` the audio duration buckets,
    `forebay.Buckets(sizes=, batch=)` with `Clips(frames=(81, 49, ...))` batches images and clips of several frame
    counts at a batch size per key, and `forebay.Budget(seconds, buckets=, ...)` replaces `.audio(budget=)`;
    `Budget(flush_epochs=True)` is `Plan(last=forebay.Last.PARTIAL)`. `Buckets(metric=forebay.BucketMetric.ASPECT)`
    picks the nearest width over height, as musubi-tuner does.
  - The plan is inspected on its own: `plan.samples(epoch=)`, `plan.steps(epoch=)`, `plan.epoch_bounds()` and
    `plan.view()` replace `pipe.steps_per_epoch()`, `pipe.epoch_bounds()` and `pipe.plan_view()`, for every unit,
    image and video batches of several frame counts included (`pipe.positions_of` and `pipe.item_at` find their
    samples too).
  - `Plan.source` is `Plan.dataset`, and a pickled plan is format version 3. `forebay.StorageWindow(columns=)` names
    the columns whose stored bytes size the windows; by default every stored column does, so a plan groups the same
    rows whichever sources read it. `forebay.prime(sources=)` takes the pipeline's sources, so a resize reaches each
    follower of an image. `Annotator.from_table(box=)` adds a set of regions of images. `Pipeline.unit_attributes`
    is removed.
  - Roles are said only on sources: `forebay.kinds.Kind(codec, dtype=, shape=)` has no role (it was the second
    argument) and `columns.arrow` no `kind_role`, and priming takes roles from `forebay.prime(sources=)` only.
    `transform(targets=)` is removed: a `.map` declares the keys it adds, `.map(fn, targets={key:
    forebay.Target(role, belongs_to=)})`, and each transform moves every follower declared before it.
    `forebay.augment.Augment` and `forebay.geometric.Geometric` take no dataset.
  - Stages find their columns by role: `Pipeline.mosaic` moves the image's `BOXES` follower and its companions
    (`Mosaic(boxes=, cls=)` are removed; `batch[forebay.keys.kept_of(boxes)]` says where each kept box came
    from), and `Pipeline.heatmaps` draws the image's points follower in its role's coordinates
    (`Heatmaps(column=, coords=)` are removed; `forebay.heatmap.apply(..., coords=)`).
    `Pipeline.attributes()` is `Plan.attributes()`, the attributes of what the plan samples (rows, spans or
    windows); `forebay.attributes(ds)` gives the dataset's rows.
  - Frame rows: `Clips(group=, tile=forebay.Tile(frames=n, stride=k))` cuts each run into windows of `n` rows every
    `k` rows (every consecutive pair with `Tile(frames=2, stride=1)`), and `forebay.Tensor(column,
    rows=forebay.RowAt(other))` reads a clip's tensor at the row `other` names.
  - Arguments that take a path or URI say so: `_dir` for a directory or `s3://` / `http(s)://` prefix, `_path` for
    one file, `_paths` for a glob or list of files. `forebay.Dataset(dataset_dir)` and `forebay.Pack(pack_dir)` (the
    `uri` attributes are `dataset_dir` and `pack_dir`). The indexers write a manifest to `manifest_dir`, relative
    paths starting from `files_dir` (default `manifest_dir`; it replaces `out=`, which was the manifest's place when
    the dataset was served over HTTP): `index.files(manifest_dir, file_paths, column=, fields_from_path=,
    files_dir=)`, `index.table(manifest_dir, rows= | rows_path=, file_columns=, scalars=, files_dir=)` (a table file
    is `rows_path=`), `index.tokens`, `index.lines` and `index.tfrecord(manifest_dir, file_paths, ..., files_dir=)`,
    `index.shards(shards_dir, pattern=, manifest_dir=, shard_paths=)`, `index.zarr(manifest_dir, store_dir, array)`,
    `index.File(files_dir=, fields_from_path=)`, `index.Template(relative_to_dir=)` and
    `forebay.lance.index(lance_dir, ..., manifest_dir=)`. What writes data takes `dataset_dir`:
    `index.tokenize(dataset_dir, text_paths, tokenizer)`, `index.from_loader(dataset_dir, ...)`,
    `writer.write(dataset_dir, ...)` and `writer.Writer(dataset_dir, ...)` (`Writer.out` is `dataset_dir`),
    `forebay.prime(source, dataset_dir, temp_dir=)`, `prime_for`, `primed_pipeline`, `priming.shard`, `pending`
    and `commit(dataset_dir)` (`PrimeReport.out` and `Shard.out` are `dataset_dir`), and
    `tools.ingest_volumes.ingest(dataset_dir, cases)`. `writer.build_pack(pack_dir, images_dir)` takes the pack first.
    `forebay.Video(manifest_path=)`, `forebay.trace(trace_path)`, `Tuning.save(json_path)` and
    `Tuning.load(json_path)`, `PlanView.save(parquet_dir)` (`PlanView.source` is `dataset_dir`),
    `forebay.kernels.cache(cache_dir)` and `bundle(bundle_dir)`, `Annotator.from_coco(json_path)`,
    `from_label_studio(json_path)` and `from_cvat_video(xml_path, ...)`. A dataset is named one way, as a
    `forebay.Dataset`: `forebay.kinds.kinds(ds)`, `set_kinds(ds, ...)`, `forebay.prime(source, ...)`,
    `forebay.gop.choose_gop(source=)` and `tools.union.union(manifest_dir, datasets)` take no strings. `out=` that
    named a batch key is `key=`: `forebay.Mixup(key=)`, `forebay.Heatmaps(key=)`. The command-line tools follow:
    `index_files MANIFEST_DIR FILE_PATHS --fields-from-path --files-dir --file-column`, `index_shards --manifest-dir
    --shard-paths`, `index_lance --manifest-dir`, `calibrate --json-path`, `plan_report --html-path`.
  - Every key derived from another joins them with `_`, in batches and in manifest columns: a camera's frames and
    crops are `cam0_frame` and `cam0_crop` (`forebay.keys.camera_key`), a further image's crop and flip `rgb_crop`
    and `rgb_flip` (`forebay.keys.meta_of(column, forebay.keys.ImageKey.CROP)`, new), a decoder's further outputs
    `cloud_intensity` (`forebay.keys.field_of(column, "intensity")`, new; they kept their own names), and a blob
    column's manifest locations `rgb_object`, `rgb_offset` and `rgb_len` (manifest format version 3: index or
    prime a dataset of an earlier version again). A derived key that is also a column of the dataset raises when
    the pipeline is made, naming both. A plan view's `meta` table names its fields `ceiling_step_ms`,
    `summary_gets_per_sample` and `estimate_*`.
  - The documentation, docstrings and messages say engine where they said lane: `forebay.options.Lane` (a plan view's
    `kind`) is `forebay.options.ViewKind`, `forebay.resources.Use(lane=)` is `engine=`, and the guide "Writing a
    lane" is "Custom formats" (`docs/guides/custom-formats.md`: a decoder). `Tuning.lane_kw` is private.

- Several video columns (cameras, `.video(column=)` called again) read one shared clip plan and never skip a clip:
  a clip that one camera cannot read is replaced, whole, by another clip of its batch in every camera (it
  raised before), and counts once in `batch["failures"]`.
- On a GPU, `Pipeline.windows` cuts its windows into `python.lookahead + 2` pinned regions of one batch, as patches
  do: `forebay.tuning.Python(pinned_mb=, steps_in_flight=)` no longer apply to it.
- The API reference is grouped by task, its signatures wrap to one parameter per line, and the main classes and
  methods each open with a short example. The docstrings, and so `help()`, read the same way. Code samples in the
  documentation fit the page at 80 columns.
- Performance: the `npy` decoder reads a column's rows as its kind gives them, with no header to parse per item,
  and copies each item's bytes whole: 297k -> 311k samples/s and 16.1 -> 13.4 us of CPU per sample, and 289k ->
  304k/s for its replacement workload, warm (Ryzen 5 3600, RTX 2060 SUPER, 32 GB). `forebay.Decoder("npy",
  column=)` takes no options: a column of `.npy` files is indexed with `forebay.index.files` or `forebay.index.table`,
  or written as `forebay.writer.Tensor(dtype, (None, ...))`.
- `forebay.index.files` and `forebay.index.table` index a column of whole `.npy` files as their arrays' data: each
  header is read once, at index time, the manifest records the range of the data, and the column's kind is
  `Kind(forebay.Codec.RAW, dtype, (None, *row))`. A file of another dtype or row shape than the column's first, in
  Fortran order, big-endian, truncated or not a `.npy` array is refused at index time, and the error names it.
- A `forebay.kinds.Kind`'s shape may be ragged in its first axis, `(None, 16)`: any number of rows of 16. The
  manifest stores the ragged axis as a null item of the shape, and `writer.Tensor(dtype, (None, 16))` records that
  shape in its column's kind (it recorded none). A `None` past the first axis, in a `Kind` or a `writer.Tensor`, is
  refused.
- Performance: the gap across which reads of one file or object merge comes from where the data is: 16 KiB for local
  files and 256 KiB for remote stores (it was 256 KiB everywhere, 64 KiB in the image lane), for every lane;
  `forebay.tuning.IO(coalesce_kb=)` overrides it. Shuffled small rows of a local file no longer read the bytes between
  them: npy decode 142k -> 297k samples/s and its replacement workload 92k -> 290k/s warm, reading 2.6 KB per sample
  instead of 44 KB, and the CPU patches lane 2.8k -> 3.0k/s (Ryzen 5 3600, RTX 2060 SUPER, 32 GB).
- Images beside tensors are joined natively: both lanes take one plan's steps, and every step's failures are
  settled once across them, so an unreadable image is replaced, whole, in both lanes (counted once) instead of
  raising, and later samples keep their positions. An image beside other lanes (tensors, other image columns) keeps
  its slot when its bytes cannot be read, as a failed decode does, rather than moving its later samples on.
- The audio and patch lanes replace a failed clip or patch whole, as the other lanes do: it takes the next clip or
  patch of its batch that succeeded (wrapping around), with every output of its slot (audio samples and `length`;
  patch image, label, `class`, `centre` and `start`; the `.fields()` values, list fields included; `row`,
  `position`, `epoch` and `draw`). Before, a failed clip was delivered as zeros of length 0 and a failed patch as
  the pad value. `batch["replaced"]` lists the replaced real slots as (slot, source slot) pairs. A step whose every
  real clip or patch failed raises (by default; see `failed_step=`) when the consumer reaches it, after the steps
  before it; audio raised only when every read of a step failed, and could raise before earlier steps were
  delivered. Their `failures` count only real samples, as the image lane's does.
- The error of a step whose every sample failed names `failed_step=`, and a tensor lane raises it when the consumer
  reaches that step, after delivering the steps before it.
- A failed example is replaced whole. When an image does not decode, or any tensor column of a row is corrupt, too
  large for its column or unreadable, every output of the slot comes from another example of the batch (the next
  one that succeeded, wrapping around): the pixels or tensors, the label, the `.fields()` values, `row`, `position`,
  `epoch` and `draw`. Before, the image lane copied another slot's pixels under the failed row's label, fields and
  identity, and the tensor lane zeroed the failed column and delivered the row's other columns. Images with tensor
  columns replace an example that either lane lost in both. `batch["failures"]` counts each failed example once
  (a row whose two tensors failed counted twice), and `.python(on_error=forebay.OnError.REPLACE)` picks the
  substitute the same way. A clip is one example: a video clip that fails to decode, or an image clip
  (`.image(clips=)`) with a frame that fails, is replaced by another clip of the batch with its frames, audio,
  features, extra, label, `.fields()` values, `row`, `unit`, `position`, `epoch`, `draw`, start and frame numbers.
  Before, a video clip took another clip's frames, audio and features under the failed clip's label, fields and
  identity, and an image clip replaced frame by frame. Several cameras replace a clip any camera lost in every
  camera. `batch["replaced"]` of a video batch lists only real (not padding) slots.
- A step whose every real example failed raises (`every example of step N failed`) instead of delivering zeros.
- A saved state's plan fingerprint is versioned (`state["format"]`) and binds the image lane's bucket mapping and a
  `.python` stage's failure policy (`on_error=`) besides the fields it bound before. `load_state_dict` names the
  parts of the plan that differ (the dataset's rows, the sampling rules, the bucket mapping, the batch costs and
  limits, the epoch tail policy, the failure policy) and refuses a fingerprint of another format version. States
  saved by an earlier forebay carry no format: resume them at their step by passing the state without its `plan`
  key. Runtime tuning stays out of the fingerprint.
- An integer or bool column with missing values stays exact: `forebay.writer.Writer`, `forebay.index.from_loader`,
  `forebay.index.table` (lists, pandas nullable columns and NumPy masked arrays), Lance and Parquet indexing,
  `union` and priming store it as a nullable Arrow column in its dtype, where it was float64 with NaN (adjacent
  int64 IDs past 2**53 collapsed). `forebay.attributes(ds).stored` holds it as a NumPy masked array, `where=` and
  weights see a missing value as NaN, and an integer `*_id` category codes it -1. `union` refuses a common dtype
  that cannot hold every value (a float with an integer past 2**53), and int64 with uint64 is int64 when the
  values fit.
- `Pipeline.state_dict()` always records the rank layout (`ranks`, `rank`), before the first batch too.
- `Pipeline.fields` keeps each column's written dtype: int64, int32, float64, bool and so on, instead of float32
  for every number. int8, uint32 and uint64 widen to int16, int64 and int64; an integer or bool column with missing
  values keeps its dtype, with 0 at each missing value and a bool `<name>_is_null` field
  (`forebay.keys.is_null_of(name)`) beside it; an annotation's numbers are float64; categories stay int64 codes, and integer `label`
  / `*_id` columns arrive as their values. The `.python` stage's samples carry the same values. Cast in a `.map`
  where a float32 input is needed.
- `forebay.attributes(ds).stored` holds the dataset's own number and bool attributes in their written dtypes, and
  bool columns are numeric attributes. The manifest records each number column's written dtype and declared
  category columns in `columns.arrow`.
- In Rust, `forebay_manifest::Meta` has `category_columns` and `dtypes`, and `ManifestWriter` records each number
  or bool scalar column's type from its rows' schema, so readers keep those dtypes for a manifest written in Rust.
- A lane reading a grouped dataset from S3 fetches the index parts its first rows need 16 at a time when it
  opens, and the rest in the background (indexes of up to about a billion rows), instead of one part after
  another as rows are first read: the first batch of a 1M-row dataset in 1,000 parts on local MinIO (Ryzen 5 3600)
  arrives in 3.0 s rather than 10.3 s. An index part that cannot be fetched at open is an error rather than a panic.
- `Pipeline.tokens` reads each step's new chunks from one task, and reads that the page cache holds complete without a
  task of their own, so `DocumentPacking` under `Shuffle.GLOBAL` (one read per document) delivers more samples per second.
- `forebay.gop.Video` is now `forebay.writer.Video`, the column type of video for writing and priming (it gains
  `fps` for the arrays a `Writer` encodes). `forebay.prime(transcode=)` takes it as before.
- `forebay.priming.Image` is now `forebay.writer.Image`: one type for writing and priming. Its default codec is
  PNG (lossless), and its `workers` moved to `forebay.prime(workers=)`. A `Writer` encodes FBZC and resized images
  with the same transcoder as `forebay.prime`.
- Every stage's random draws come from one 64-bit draw key per sample, `batch["draw"]`, which folds the plan seed
  into the sample's use. The `seed` argument is gone from `forebay.augment`, `forebay.geometric`,
  `forebay.mixup`, `forebay.mosaic`, `forebay.randaugment` and `forebay.text` (`forebay.text.apply(text, ops,
  draw)`), from the stage classes and from `forebay.kernels.rand.uniform(draw, op, k)`, which a Triton kernel calls
  and `forebay.random.uniform(draws, op, k)` reproduces in NumPy (`forebay.random` replaces
  `forebay.geometric.uniform`). A `.python` sample carries its `draw` instead of `seed` and `rng`, and
  `Pipeline.python` batches carry `draw`. Draws, and so augmented pixels, differ from earlier releases for the same
  plan.
- The image lane's GPU decoded pool (`forebay.tuning.Image(gpu_pool_mb=)`) evicts by next use when the dataset
  has its images' sizes, as the audio and patch pools do: on ImageNet-500/100 with four uses per row, 256 MB of
  pool hit 31 % of the uses (13 % before) and 1 GB hit 74 % (64 % before). `plan_view` models the same placement.
- Manifests store locations and integer columns compactly: no object or offset column for files indexed in
  place, 32-bit offsets and integers when every value fits. The machine-wide copy of a manifest takes 8 bytes
  per row for files in place (it took 24), 16 for packed datasets; manifests written before still read.
- `Plan(global_batch_size=, world_size=, rank=)` replaces `Plan(batch=, rank=(size, rank))`, and the plan's
  `local_batch` is `local_batch_size`; `forebay.data_parallel` still returns `(world_size, rank)`.
- Every lane names its source column `column=`: `.audio(blob=)` and `.tensor(name=)` are now `column=`.
- `forebay.Window` (storage-adjacent rows read into a pool) is `forebay.StorageWindow`, and `forebay.Windows`
  (time spans cut from a video) is `forebay.TimeWindows`.
- The indexers (`forebay.index.files`, `table`, `shards`, `tfrecord`, `lines` and `forebay.lance.index`) return
  `forebay.index.Indexed`: `.dataset`, ready for `forebay.Plan`, and `.manifest_path`, the version published,
  with `.rows` and `.columns`. They returned the manifest's path (Lance: a result of its own).
- `pipe.iter(start_step=)` is `pipe.steps(start_step=)`, and the start is that iterator's alone: a later
  iteration starts at the resume point.
- `Pipeline` shows its one argument, `Pipeline(plan)`, to `inspect` and editors, and a short repr.
- `.image(jpeg=forebay.Jpeg.GPU)` decodes about 1.9x faster: with `RandomResizedCrop`, nvJPEG decodes only the
  crop's region (and the resize filter's reach around it, so the output is unchanged), and the decode threads no
  longer allocate device memory or create CUDA events per image.
- `.image(jpeg=forebay.Jpeg.GPU)` runs nvJPEG's Huffman decode on the GPU for images above
  `forebay.tuning.Image(gpu_huffman_px=)` (default 1,000,000 pixels; `forebay.tune` sweeps it): about 1.6x faster
  on 3 MP images. The pixels do not change.
- `forebay.index.shards` rows: `source` is `<shard>#<key>`, unique across the dataset; new columns `key` (the
  sample key, the old `source`) and `shard`.
- Built-in stages draw from `batch["draw"]` (each sample's stream position unless `Plan(draws=)` keys it by row),
  and their draw functions take `draw_keys=` where they took `positions=`; `forebay.geometric.batch_draws(batch)`
  reads it. A user kernel's binding is `forebay.kernel.DRAWS` (was `POSITIONS`), and `forebay.kernel.run` takes
  `draws=`.
- `read_arena_mb` moved from `forebay.tuning.Image` to `forebay.tuning.IO`, and sizes every lane's read arena (the
  tensor, audio, patch, video and Python lanes used a fixed size).
- The host decoded pool of the audio and patch lanes (`forebay.tuning.Pools(decoded_pool_mb=)`) evicts by next
  use: the plan gives every use ahead, so a full pool drops the value needed furthest ahead and skips values
  needed later than all it holds. On an oversampled audio plan with a pool of two thirds of the rows, hits rose
  from 101 to 143 of 168 possible (first in, first out before).
- The top level of `forebay` holds what a training script writes: 89 names, and `dir(forebay)` lists them with
  the submodules. Tools and specs for one task moved to their submodule, and the old top-level names are gone:
  `forebay.priming` (`Image`, `plan_prime`, `prime_for`), `forebay.gop` (`Video`, `choose_gop`), `forebay.writer`
  (`build_pack`, `encode_blob`, `decode_blob`), `forebay.annotations` (`annotate`, `list_annotations`,
  `Category`, `Numeric`, `Tags`), `forebay.kinds` (`Kind`, `kinds`, `set_kinds`), `forebay.text` (`Choice`,
  `Longest`, `TagShuffle`, `TagDropout`, `CaptionDropout`, `Tokenizer`), `forebay.schema` (`BatchSchema`,
  `BatchField`), `forebay.sizing` (`short_edge_sizes`), and `forebay.options` for the enums `Gop`, `Encoder`,
  `X264Preset`, `PrimeOrder`, `PrimeStore`, `AttrKind`, `FindingKind`, `Severity`, `Lane`, `Match` and `Option`.
  `forebay.prime`, `forebay.attributes` and the transforms stay at the top level.
- Iteration warns once per loop at the first sample that fails to read or decode (it is filled with another
  sample and counted in `batch["failures"]`); `to_torch(max_failures=0)` raises instead.
- `Plan` and `Dataset` refuse inputs they cannot read when they are built, with a message that names the fix:
  a source that is not a `forebay.Dataset` or `forebay.Pack` (a path string, a torchvision `ImageFolder`), torch
  `DataLoader` keywords (`batch_size=`, `drop_last=`, `sampler=`, `num_workers=` and others), `shuffle=True`, and
  URLs other than local paths, `s3://` and `http(s)://` (`gs://` and `hf://` name what to use instead).
- `forebay.index.files` warns which images have no readable header when it cannot record `width` and `height`.

- Window plans free each delivered step's batch, and count copies in an array instead of a hash map: a long
  epoch keeps only the steps between delivery and read-ahead.
- Reading a manifest's columns into Python copies each value once instead of about five times, and decodes only the
  columns asked for; a local dataset's stored bytes are summed over its memory-mapped manifest (10^7 rows: 632 to
  93 MB). Object paths are shared between the manifest and the lanes instead of copied for each lane.
- Writing media files (`forebay.writer.Writer`, priming) copies each stored byte twice instead of about seven times:
  the values go to Rust as they are, and Rust writes the file. Writing 2 GiB of 1 MiB blobs to a local disk went
  from 169 to about 270 MiB/s, with a peak of 2.2 GiB of memory instead of 4.2 GiB.
- `forebay.tune` also tries `io.inline_first` (on or off) for local sources, where reading page-cache hits on the
  calling task instead of a task of their own depends on the machine.
- Mosaic returns a batch's output boxes and classes from Rust packed, and splits them into the per-image arrays in
  one call of the array library, instead of a copy and a wrap per image: its Python per batch of 64 images fell from
  about 1.7 ms to 0.35 ms (Ryzen 5 3600).
- `patches(intensity=)` maps the image in the lane: one kernel into the float32 batch on the GPU, Rust on the CPU,
  instead of three array-library operations per batch in Python. `to_dlpack()` pipelines can use it.
- `Pipeline.offsets` gathers in Rust over the values array in place and sends GPU batches up with one pinned upload
  on its own stream. A pageable copy waited for the step's GPU work queued before it: with a matmul step on an RTX
  2060 Super, the stage took 18 ms of host time per batch and now takes 0.3 ms. Its NumPy outputs are writable.
- `.python(fn)`: `sample["rng"]` is each worker thread's NumPy generator, set from the sample's seed just before the
  call, instead of a new generator per sample (1.6 µs instead of 10 µs per sample, on the submitting thread no
  longer). Draw from it during the call. Its draws for a given seed differ from before.
- The text ops (`Choice`, `Longest`, `TagShuffle`, `TagDropout`, `CaptionDropout`) run in Rust on the column's
  memory-mapped strings, with forebay's keyed draws instead of a NumPy generator per item. A batch of 256 captions
  with four ops takes 0.26 ms instead of 22 ms (Ryzen 5 3600). The same seed now gives different captions than
  before, with the same distributions.
- The tensor lane reads each item straight into its slot of a CPU batch, with no staging copy. On a Ryzen 5 3600
  with the data in the page cache, the lane went from 4.4 to 8.9 GB/s, about the speed of reading those bytes into
  fresh memory, and uses a fifth of the CPU time it did.
- CPU pipelines whose stages are all forebay's own (`.transform` and the other built-in stages) run them two batches
  ahead on a helper thread, as GPU pipelines do: their native work releases the GIL. A CPU pipeline with
  RandomResizedCrop, HFlip, ColorJitter and Normalize and a 5 ms training step went from 128 to 196 steps per second.
- The CPU image path converts resized pixels to planar with AVX2 when the CPU has it (one thread: 3,130 to 4,150
  images per second with RandomResizedCrop on the toy set); the CPU video decoder interleaves chroma for the GPU
  with vectorised rows (about 230 microseconds less CPU per 1080p frame; decode-bound here, so the same frame rate);
  audio packets decode straight into the clip's samples.
- Fewer copies and allocations on the CPU paths: FBZC blobs decode with each thread's zstd context, unfiltered
  ones straight into the output; the CPU resize scratch grows once instead of being zeroed per item; built-in CPU
  stages with outputs of several sizes (mixup, geometric targets) keep a recycled buffer for each instead of
  reallocating one every batch; the planners read weights and groups as arrays; and the window plan's data size
  reads the manifest's length columns only.
- A shard worker (`priming.run(shard)`) reads only its own slice of the plan: `priming.shard` writes each shard's
  and staging task's rows, blobs and source objects, and a worker loads those instead of the whole plan. On a
  prime of 10 million rows, a worker of a 65,000-row shard decodes 5.8 MB of plan tables instead of about 730 MB
  and peaks at 133 MB (`bench/prime_memory.py`, one machine).
- A manifest records the digest of its rows' keys when it is written, and a checkpoint's plan fingerprint reads it
  instead of hashing every key in Python.
- Planning a prime runs in Rust with no per-row Python: the lane planner gives the plan order, a million samples at
  a time in parallel with a bit per row, and the blob table is one sort of packed keys on the manifest's arrays in
  place. On a million rows, `prime(dry_run=True)` peaks at 164 MB above import instead of 474 MB; on ten million,
  1.4 GB and 18 seconds (`bench/prime_memory.py`, one machine).
- `batch["crop"]` and `batch["flip"]` are replayed from each image's size as its decode read it from the header,
  so they are the boxes the decoder applied even where the manifest records other sizes or none (packs,
  datasets without `width` and `height`). They are NaN only for an item that failed to decode.
- The native executors read per-batch positions, labels, crop boxes and mosaic sizes through the buffer
  protocol (`forebay._forebay` takes NumPy arrays), so no stage builds a Python list per batch.
- `Pipeline.image()` only reads: it no longer sizes, crops or flips, so nothing random happens unless a pipeline
  asks for it. Sizing is a transform, in [`Pipeline.transform`][forebay.Pipeline.transform] (renamed from
  `Pipeline.augment`), whose chain opens with the new sizing transforms `forebay.Resize`, `forebay.CenterCrop`,
  `forebay.RandomResizedCrop` and `forebay.ResizeShortestEdge`. Forebay runs them, and an `HFlip` right after them,
  inside the decoder, with the same pixels and draws as before. `.image(size=224)` with its old random default is
  now `.image().transform(forebay.RandomResizedCrop(224), forebay.HFlip())`; `crop=CENTER, crop_resize=256` is
  `forebay.Resize(256), forebay.CenterCrop(224)`; `crop=NONE` is `forebay.Resize((h, w))`, with
  `fit=forebay.Fit.CONTAIN` for a letterbox; `crop=COVER` is `forebay.Resize((h, w), fit=forebay.Fit.COVER)`;
  `crop=SHORT_EDGE` is `forebay.ResizeShortestEdge`. `interpolation=` moves to the sizing transform, and
  `.image(resize=forebay.Resize.CPU)` is `.image(resize_on=forebay.ResizeOn.CPU)`. Without a sizing transform
  the images keep their stored size, and a pipeline whose images are not all one size says so when it is built.
- `Pipeline.video()` only reads too: `size=`, `fit=` and `pad=` move to a `forebay.Resize((h, w))` that opens the
  transform chain (`fit=forebay.Fit.CONTAIN` for a letterbox, `fill=` for the padding colour), which the video
  decoder runs as before. A list of shapes is `.video(buckets=[...])`, and the per-video bucket indices that
  `buckets=` took are `bucket_of=`, as for images. Without a `Resize`, the frames keep their stored size.
- `Pipeline.geometric` is part of `Pipeline.transform`: a chain of geometric ops only keeps the dtype, so uint8
  images stay uint8 as they did, and the targets follow as before.
- Lanes read each row's location and label from the manifest when they plan or read it, instead of copying every
  row into their own tables when they open: the manifest's arrays are memory-mapped and shared by every process
  on a machine. On a 100-million-row image dataset a process adds 0.05 GB of its own memory (it added 54 bytes per
  row before) and reaches its first batch in 0.2 s (7 s at 20 million rows before). A primed dataset's index parts
  are mapped the same way instead of decoded into each process (20 million rows: 0.36 GB of private memory after
  200 shuffled batches, now 0.07 GB). Image batches read only the `width` and `height` columns for their crop
  boxes, not every attribute.
- A manifest version is one file, `_forebay/vNNNNNNNN.penstock`: a ZIP archive of the version's Arrow tables,
  each stored without ZIP compression and aligned, so forebay memory-maps them or fetches each with one ranged
  read, and `zipfile` or `unzip` open them. Writers claim each version number (`vNNNNNNNN.claim`) before
  publishing, so racing writers never collide and a number is never reused. Manifests written by earlier
  pre-releases (a version directory per version, or tables in `_forebay/` itself) are not read: index or prime
  the data again. `python -m forebay.tools.upgrade_manifest` is removed.
- `Dataset.manifest_dir()` is now `Dataset.manifest_path()`: it returns the current version's penstock.
- Annotation sets and kind corrections are tables in the manifest's penstock: committing a set or calling
  `set_kinds` publishes a new manifest version, and indexing the dataset again or priming it carries them over.
  A set is stored in row order without repeating the row keys; one carried into a version whose rows changed keeps
  its keys and re-joins by them. Each version holds the newest version of each set; `forebay.list_annotations`
  and `forebay.attributes(sets=)` find older set versions in older manifest versions. Priming carries annotation
  sets from and to object stores too.
- `forebay.prime`'s `file_mb` defaults to 256 MiB for an object-store output (1024 MiB locally): each media file is
  built in memory and held while it uploads, so 1 GiB files with several workers took a remote prime to 16 GB of RAM.
- A GPU pipeline whose map stages are all forebay's own (`.transform`, `.mixup`, `.mosaic`,
  `.heatmaps`, `.kernel`) produces 2 batches ahead on helper threads by default, so the stages' kernel launches
  leave the training loop's thread. ImageNet-500 with RandAugment, Normalize and RandomErasing and a small model on
  an RTX 2060 SUPER: 12.0k to 15.0k images/s with the training step, the batches bit-identical. A user `.map` still
  runs inline unless `forebay.tuning.Loader(prefetch=)` says otherwise.
- Video indexing (`forebay.index.files`, folder sources indexed on the fly) reads each file's packets in-process
  with the FFmpeg libraries the wheel bundles, instead of running the `ffprobe` program: indexing a video no
  longer fails when `ffprobe` is not installed. The indexes are byte-identical to ffprobe's on 44 test files
  (MP4, MOV, MKV, WebM, AVI; H.264, HEVC, VP9, AV1, MPEG-4, FFV1), and building one takes about 5 ms instead of
  about 140 ms. The bundled FFmpeg adds the AVI demuxer. `forebay-index` gets a `libav` feature; without it,
  `ingest` returns `IngestError::Unavailable`.
- The video lane's default NVDEC sessions are one per NVDEC engine, and at least 3: 5 on an A100 and 7 on an H100,
  where 3 left the engines about half busy (`forebay.capabilities.nvdec_engines`, `Gpu.nvdec_engines`).
- `Pipeline.check()` raises `forebay.check.CheckFailed`, which carries the report, when it finds an error.
  `raise_on=forebay.Severity.WARNING` fails on warnings too; `raise_on=None` only returns the report, as before.
- A batch rule met by fewer planned batches than its `min_share` is an error, not a warning.
- Prime reports give sizes in B, KiB, MiB or GiB, whichever fits.
- A batch's `row`, `position` and `epoch` are int64 NumPy arrays (they were Python lists, or for image clips a
  host tensor of the output library), whatever the output library. The lanes hand every per-item value to Python as
  one buffer instead of a Python object per value, and work out each item's epoch themselves. Code that compares
  them with `==` against a list, or prints them, needs `.tolist()`. The video lane's `start` and `unit`, the audio
  lane's `length` and the patch lane's `class`, `centre` and `start` arrive the same way.
- Image batches get their `crop` and `flip` from the lane, which draws them, instead of drawing them again in Python
  on every batch. With `forebay.ResizeShortestEdge`, `image_size` comes from the lane too.
- The image and video lanes put `label` on the GPU themselves, and the image, video and tensor lanes gather and
  upload the columns asked for with `Pipeline.fields`, without Python on the path of each batch. `to_dlpack` delivers
  `label` and the fields as GPU tensors like the images (they were NumPy arrays); `to_jax` imports them on the GPU,
  as int32 unless `jax_enable_x64` is set. A ragged tensor column's `<name>_len` comes from the lane.
- The `forebay-image` and `forebay-audio` crates are merged into `forebay-codec`, the crate of forebay's codecs:
  `forebay_image::X` is `forebay_codec::image::X` (the crate's `image` feature, which needs libjpeg-turbo), and
  `forebay_audio`'s decoding and resampling are `forebay_codec::audio`. Its track decoder and timeline refinement
  (`TrackDecoder`, `refine_timeline`, `refine_file`) are `forebay_index::audio`, and the JPEG pack
  (`forebay_engine::pack`) is `forebay_codec::pack`. `forebay-image` and `forebay-audio` get no new versions on
  crates.io.
- The services that engines reuse move from `forebay-engine` to the new `forebay-runtime` crate: row planning and
  reads (`forebay_engine::rows`, `group`), window reads (`window_io`), the decoded pool (`decoded_pool`), the cache
  of remote reads (`plan_cache`), `footprint`, `trace`, `tuning` (`Tuning`, `CacheStore`), `Rank` with the plan
  helpers (`epoch_first_step`, `valid_items`, `epochs_of`, `row_positions`, `release_delivered`) and the CPU decode
  runner (`forebay_engine::decode::{open, find, DecodeLane, DecodeConfig, decode_step}`) are `forebay_runtime::...`
  under the same names. The built-in decoders stay in `forebay_engine::decode` (`NPY`, `IMAGE_TILES`). A dataset is
  opened as a `forebay_runtime::dataset::Dataset`, which holds its transport and the manifest version it was
  opened at.
- The `forebay-cuda` crate is now `forebay-gpu`, which depends on no forebay crate but `forebay-core`:
  `forebay_cuda::X` is `forebay_gpu::X`, except clip decoding from an index (`forebay_cuda::clip`), now
  `forebay_engine::video_clip`, and the CPU colour conversion of video frames (`forebay_cuda::color::{HostPlanes,
  convert_host, convert_host_reference, nv12_to_rgb_reference}`), now `forebay_engine::video_color`. `forebay-cuda`
  gets no new versions on crates.io. `forebay-gpu` and `forebay-runtime` build without the CUDA toolkit or FFmpeg
  and are in the workspace's default members.
- The join of several engines over one plan moves from `forebay-engine` to the new `forebay-pipeline` crate, which
  depends on `forebay-source` alone: `forebay_engine::join::X` is `forebay_pipeline::join::X`. The coordinator is
  generic over its branches' error type: `Join::step` returns a `forebay_pipeline::join::Error<E>`, the branches'
  own error `E` or one of the join's (a stopped join, a branch count, a malformed part, a failed slot beyond the
  slots, branches that disagree), and `finish_all` returns `E`. The debug switches and test fault injection
  (`forebay_engine::debug`) are `forebay_runtime::debug`. `forebay-pipeline` is in the workspace's default members.
- A CPU decoder runs in `forebay_runtime::decode::ItemEngine<D>`, an engine compiled for the decoder's type: a
  `PreparedItems<D>` started with a feed of row groups (`Start`), with `finish()` and a stop handle, and under
  `Policy::Report` a join's parts (`Reports`). `DecodeLane` and `DecodeConfig` are gone (`ItemConfig` holds the
  settings). A `Registration<D>`'s `open` returns the decoder's own type instead of a `Box<dyn CpuDecoder>`, and a
  build's list of decoders is a slice of `&dyn forebay_runtime::decode::Registered`. `decode_batch` and
  `Parallel::for_each` are generic over the decoder and the work, so no per-item call is dynamic.
  `decode_items_in` decodes into buffers a `Buffers` hands out (the engine's reuse the output buffers of steps the
  consumer has dropped), and leaves a failed item's rows in place for a replacement, which then copies each output
  once (`Decoded::clear_failed` clears them otherwise; `decode_batch` does both).
- Batch delivery moves from `forebay-engine` to `forebay-runtime`: `forebay_engine::device::X` (`Device`, `DType`,
  `BufferPool`, `DeviceTensor`, `HostTensor`, `BatchTensor`, `Imported`, `View`, `Memory`, `FieldColumn`,
  `FieldList`, `gather_fields` and the rest of the module) is `forebay_runtime::device::X`, and `forebay_engine` no
  longer re-exports these names at its root. Their errors are `forebay_runtime::Error`, which has a `Cuda` variant.
- The tensor lane and the `npy` decoder move from `forebay-engine` to the new `forebay-tensor` crate:
  `forebay_engine::tensor::X` (and the root's `TensorLane`, `TensorBatch`, `TensorConfig`, `TensorSpec`,
  `TensorCodec`, `PreparedTensor`) is `forebay_tensor::tensor::X`, and `forebay_engine::decode::NPY` is
  `forebay_tensor::npy::NPY`. The tensor lane's errors are `forebay_tensor::Error`. `forebay_engine::decode::BUILT_IN`
  is gone: a build lists its decoders itself. The blob locations of a lane's columns are
  `forebay_runtime::rows::manifest_locs`. `forebay-tensor` builds without the CUDA toolkit or FFmpeg and is in the
  workspace's default members.
- The token lane moves from `forebay-engine` to the new `forebay-tokens` crate: `forebay_engine::tokens::X` is
  `forebay_tokens::tokens::X`, and its errors are `forebay_tokens::Error`. `forebay-tokens` builds without the CUDA
  toolkit or FFmpeg and is in the workspace's default members.
- The audio lane moves from `forebay-engine` to the new `forebay-audio` crate: `forebay_engine::audio::X` is
  `forebay_audio::audio::X`, and its errors are `forebay_audio::Error`. `forebay-audio` builds without the CUDA toolkit
  or FFmpeg and is in the workspace's default members. The plan helper that reports a batch's epochs and real items
  is `forebay_runtime::BatchEpochs`.
- The Zarr window lane moves from `forebay-engine` to the new `forebay-zarr` crate: `forebay_engine::zarr::X` is
  `forebay_zarr::zarr::X`, and its errors are `forebay_zarr::Error`. `forebay-zarr` builds without the CUDA toolkit
  or FFmpeg and is in the workspace's default members.
- The libavcodec decoder of the video lane's CPU workers and the AVIF still-image decode move from `forebay-engine` to
  `forebay-codec`, behind its new `libav` feature (FFmpeg's libavcodec): `forebay_engine::decode_avif_rgb` and
  `decode_avif_planes_only` are `forebay_codec::libav::decode_avif_rgb` and `decode_avif_planes_only` (with the
  `image` feature too), and the decoder is `forebay_codec::libav::CpuDecoder`. `forebay_engine::size_columns` is
  `forebay_runtime::size_columns`.
- The image lane, the patch lane and the `image_tiles` decoder move from `forebay-engine` to the new `forebay-image`
  crate: `forebay_engine::image::X` (and the root's `ImageLane`, `ImageBatch`, `ImageConfig`, `ImageClips`,
  `CenterResize`, `CropMode`, `Extra`, `ExtraCodec`, `Interp`, `JpegDecode`, `Resize`, `Source`) is
  `forebay_image::image::X`, `forebay_engine::patch::X` is `forebay_image::patch::X`, and
  `forebay_engine::decode::IMAGE_TILES` is `forebay_image::decode::IMAGE_TILES`. Their errors are
  `forebay_image::Error`. `forebay_engine::quiesce` no longer stops the image lanes' GPU library decodes: call
  `forebay_image::image::quiesce_gpu_decodes` after it. Like `forebay-engine`, `forebay-image` needs libjpeg-turbo
  and FFmpeg and is not in the workspace's default members.
- The video lane moves from `forebay-engine` to the new `forebay-video` crate: `forebay_engine::video::X` (and the
  root's `VideoLane`, `VideoBatch`, `VideoConfig`, `VideoUnits`, `AudioOut`, `FeatOut`, `Crops`, `Facts`, `Short`,
  `SourceKind`, `Spacing`) is `forebay_video::video::X`, and `forebay_engine::video_clip` and `video_color` are
  `forebay_video::video_clip` and `video_color`. Its errors are `forebay_video::Error`. `forebay-video` needs FFmpeg
  and is not in the workspace's default members. The run-time selection of CPU code's instruction set moves from
  `forebay-cpu` to `forebay-core`: `forebay_cpu::simd::X` and `forebay_cpu::multiversion!` are `forebay_core::simd::X`
  and `forebay_core::multiversion!`.
- `forebay-cpu` is renamed `forebay-augment`, and the stage executors move into it from `forebay-engine`:
  `forebay_cpu::X` is `forebay_augment::X`, and `forebay_engine::augment_exec`, `geometric_exec`, `kernel_exec`,
  `offsets` and `quiesce` are `forebay_augment::augment_exec`, `geometric_exec`, `kernel_exec`, `offsets` and
  `quiesce`. The executors' errors are `forebay_augment::Error`. `forebay-augment` builds without the CUDA toolkit
  and is in the workspace's default members.
- `forebay-engine` is removed: its lanes and executors are in the format crates and `forebay-augment`. Its root's
  `Buf` and `Align` are `forebay_core::Buf` and `forebay_plan::Align`, and the `tensor_h2d` example (with the `crt`
  feature) is `forebay-tensor`'s.
- `to_torch` stages each host array it copies to the GPU (a decode lane's outputs, `.fields`, metadata it uploads, the
  geometric stage's parameters, a `.python` stage's arrays and tensors) in torch's pinned memory with a NumPy copy on
  the calling thread instead of `Tensor.pin_memory()`, whose OpenMP team spun on the CPUs the engine's threads need.
  On a Ryzen 5 3600 with an RTX 2060 SUPER, confined to the six CPUs that share one L3 cache, the `npy` decoder
  delivers about 1.8 times the samples per second (1.5 times with every hundredth array corrupt) and `pointcloud`
  about 2.8 times. A decode lane also reuses the output buffers of the steps the consumer has dropped; with both,
  `image_tiles` beside list fields delivers about 1.24 times the conversations per second.

### Removed

- The `forebay-explain` crate and its command-line tool, which estimated a sampling configuration's cost with the
  sampler options of earlier releases. `pipe.explain()` and `plan.view(resolve=True)` do that for every source.
- `SampleKey.SEED` and `SampleKey.RNG` of `forebay.keys`: a `.python` sample has no `seed` or `rng` key (it has `draw`).
- `len(pipe)`: the step loop has no end; `pipe.steps_per_epoch(e)` counts an epoch's steps, and
  `len(forebay.Epochs(pipe))` is a trainer's length.
- `index.files(label="parent")`: pass `fields_from_path=forebay.index.PARENT` (the same labels), or
  `fields_from_path=forebay.index.IMAGE_FOLDER` for torchvision's `ImageFolder` labels.

### Fixed

- A directory that was never indexed says so, and how to index it, the first time its manifest is read
  (`len(dataset)`, `plan.steps()`, the first batch): "`DIR` has no forebay manifest ...: index its files first, with
  forebay.index.files ...". It raised an IO error about the manifest's own files.
- `pipe.explain()` reports map stages that run ahead on a helper thread (forebay's own stages, and any with
  `forebay.tuning.Loader(prefetch=)`) as such. It counted their time as part of the loop's wait and advised prefetching
  them, with an estimated gain divided by that wait.
- `plan.view()` of an audio plan batched by `forebay.Budget` over several ranks shows what each rank is delivered. At an
  epoch's end, a rank with no batch left gets a filler batch (another rank's clips again, delivered empty), and the view
  listed its clips as the rank's own.
- A remote dataset written again at the same URL is read afresh. Its manifest's index parts, cached on local disk, and its
  metadata and columns, cached in the process, are kept per manifest file rather than per version number: they returned the
  earlier dataset's rows.
- `forebay.index.from_loader` records the width and height of its image columns, as `forebay.writer.Writer` does:
  `forebay.Image()` without a sizing transform refused its datasets.
- A manifest an indexer publishes elsewhere (`forebay.lance.index(manifest_dir=)`, `forebay.index.files(files_dir=)`, ...) reads the
  data where it is: its objects were taken as a moved dataset's and looked for under the manifest's directory.
  `forebay.lance.index` also indexes a nullable bool column, its nulls masked.
- `forebay.UnitTable(clamp=)` with `.video(offsets=)`: a unit that starts before the video's first frame, or
  whose last frame is the video's last, is read at its own times, its frames outside the clamp repeating the
  clamp's edge frame as LeRobot pads. Such a unit was moved inside the video, so its frames came a frame or two
  late.

- `forebay.prime` transcodes AVIF images (they failed as "not a png"), with the decoder the image lanes use.
- A JPEG primed as `forebay.Codec.JPEG` keeps its source's chroma subsampling. A 4:4:4 source was encoded 4:2:0,
  which lost colour detail and could fail the prime's 30 dB verify.
- Two pipelines over one remote dataset opened at different manifest versions at once (one built while a new
  version is published, or two built at the same time) each keep their own cache of remote reads
  (`forebay.tuning.IO(cache_mb=)`). The cache was chosen by the newest version any pipeline had opened, so the older
  version's pipeline could share the newer one's cache and read bytes cached from the other version. A pipeline that
  opens an older version no longer removes a newer version's cache directory.
- A loop that ends, raised included, frees every lane's threads, read buffers and device memory at once (image,
  tensor, token, video, audio, patch and window lanes, decoders and the Python stage's reads), instead of when the
  cycle collector frees a pipeline that a traceback still holds (with the GIL disabled, repeated loops could
  exhaust memory); a closed lane raises if it is used again.
- An error the image, tensor or token lane meets after handing out the loop's last batch (a failed device copy or
  upload, a corrupt chunk in the GPU decompression of a delivered image) raises when the loop ends, instead of being
  dropped with the lane. Ending a loop with batches produced ahead (`forebay.tuning.Loader(prefetch=)`) no longer
  waits for a lane's pending batch first.
- A tensor pipeline over a window plan raises the error that stopped planning its next step, after the steps before
  it, instead of `lane stopped`.
- A pipeline of several lanes (image columns with tensors, several image columns, several cameras) could deliver
  and checkpoint a misaligned step when an image read failure shifted one lane while another lane replaced a failed
  sample: the replacement hid the shift. The lanes' rows, positions, epochs and draw keys (a camera's clip unit too)
  are compared before any replacement, and a step on which they differ raises before it is delivered.
- A `.map` that raised, or a batch that exceeded `max_failures` / `max_failure_rate`, could leave `state_dict()`
  past the batch the loop never received, or count it in `stats()`, so a resumed run skipped it. Progress and the
  delivery counters change together, right before a batch is yielded, for `steps()`, `epoch()`, prefetching and
  several devices; the failure limits are checked against the totals with the batch.
- `explain()` divided the waits of the last 10,000 batches by the whole run's time, so a long run looked
  training-bound; it uses the run's total wait. `stats()["wait_ms_mean"]` is the whole run's mean too. Every
  report sets `loader_bound` from one verdict, at a tenth of the time waited (the token and `.python` reports left it
  unset or used a fifth).
- Closing or dropping a pipeline whose lanes were computing a `forebay.Order` epoch could hang the process: a lane
  is dropped with the GIL released.
- `Tuning(loader=Loader(lookahead=))` did not reach the token lane, so `forebay.tune` compared identical settings.
- `resources()` lists the token lane's read arena, staging regions and output batches, and each image column of a
  pipeline with several.
- A JPEG whose header broke off (inside a Huffman table, or a frame with no scan before the data ended) could make
  the CPU decode thread that met it fail every image after it, or decode the next image with an earlier image's
  size and never return, stalling the loop. Such a JPEG is one failed sample: the thread's decoder starts afresh
  after any failure.
- A list column whose lists were all empty (a table of conversations none of which has an image, say) was stored as
  a column of strings and missing from `.fields`; it is a list column of numbers, delivered empty with its offsets.
- An image lane that resizes on the CPU replaced a failed sample of a 16-bit, float or multi-band image column with
  the wrong number of bytes of its substitute.
- A `forebay.Budget` whose seconds, bucket budgets or quadratic term are not positive numbers raises when the
  pipeline opens. Such a budget was planned as given (a zero budget gave one clip per batch).
- An image-clip batch (`.image(clips=)`) delivers one `label`, `position`, `epoch` and `draw` per clip. It delivered
  the first clip's for every slot (the first `B` of its frames' values).
- A list column of integers with an empty or missing list in some rows is stored as integers: such a column was
  stored as float64, which rounded values past 2**53.
- `priming.primed_pipeline` reads a dataset written by `forebay.prime` from a lossless source as PNG. It opened the
  kept PNGs as FBZC, so every image failed and arrived as zeros.
- An image lane decoding compressed (FBZC) images on the GPU raises at the next batch when nvCOMP reports a corrupt
  chunk. The status was checked, but its error only surfaced when the loop had waited 5 ms for a batch.
- A window plan with a `forebay.tuning.IO(read_arena_mb=)` too small for its windows raises when the pipeline opens,
  naming the size it needs, instead of stalling or failing every read.
- `plan_view()` of a `.python` or `.fields()` pipeline leaves a remote dataset's disk cache as it is: it plans the
  steps without advancing the cache's next uses past them.
- `load_state_dict` refuses a `forebay.Budget` audio state saved past step 0 on another world size, naming both:
  a budget's batches depend on the world size, so resuming two ranks' state on one repeated their clips. A plan
  fingerprint covers an audio lane's buckets, budget and clip length and a video lane's buckets, and a saved bucket
  cursor is refused under another bucket assignment.
- `pipe.item_at(position)` on a token pipeline with `Documents(cu_seqlens=True)` returns the sample's own
  `cu_seqlens`, from 0 to `seq_len`, and its `max_seqlen`; they were left out.
- A loop that keeps more batches than the lanes' output buffers no longer deadlocks the pipeline: the Transformers
  `Trainer` and TRL with gradient accumulation (which hold an optimizer step's micro-batches while fetching the
  next step's), or a list of kept tensors. When the loop holds every output buffer and asks for the next batch,
  the lane makes another buffer (on the device, or on the host on the CPU) and keeps it, so the pool grows to what
  the loop holds; loops that release their batches use the same buffers as before. Every lane is covered (image,
  video, audio, tensor, patches, tokens). The 30 s "held all N output batch buffers" warning is gone, and the
  trainer examples no longer raise `loader.max_batches_out`.
- `forebay.index.tokenize` raises on a record value that is not text (chat messages, a dict, a number, null)
  instead of tokenizing its Python representation.
- `Pipeline.fields` delivers each of the dataset's own number and bool columns in the dtype it was written with
  (an int64 ID past 2**24 no longer collapses into its neighbours as float32); see Changed.
- `forebay.tools.union.union` keeps each number and bool column's written dtype: int32, uint8, float32 and bool
  columns were widened to int64 and float64. Where the datasets wrote a column in different dtypes it takes
  NumPy's `result_type` of them. A column that is text in every dataset that has it stays text.
- A path template's string field (`forebay.index.Template("{corpus}/**")` in `forebay.index.tokens`, `files`,
  `table` and `shards`) is a category attribute however many files share each value: with one or two files per
  value it was dropped from `forebay.attributes`. String columns with exactly half their values distinct are
  categories too.
- `Pipeline.raw_bytes(...)` without another lane delivers its `.fields(...)` in the batch; they were left out.
- `Plan(rows=)` on a token pipeline selects rows: the streams are built from the named rows alone, so no window
  holds a token of a row left out. The selection was ignored, and the window at the end of a selected row ran on
  into the next row.
- Token pipelines take `Plan(last=forebay.Last.PARTIAL)` and `Last.DROP`. With `PARTIAL`, `pipe.epoch(e)` holds
  every window once, ending with a smaller batch (an empty one on ranks past the last window), so held-out
  perplexity counts each target once. Before, only `Last.WRAP` was accepted, and an evaluation epoch's last batch
  repeated the epoch's first windows.
- Document packing on several ranks drops each chunk once the rank's stream passes its pool. A chunk whose
  documents went to more than one rank was kept for the rest of the run, so host memory grew every epoch.
- `forebay.index.tokenize` into a directory that holds an earlier run's shards removes a shard's stale `.loss`
  when it writes the shard without `prompt=`. Before, pretraining text tokenized over a fine-tuning run kept the
  old loss masks.
- `forebay.index.tokenize` chooses uint16 ids only when the largest id it writes fits, the vocabulary's or `eos`.
  A larger `eos` (`eos=70000` with a small vocabulary) was cut to 16 bits; with `width=2` it is now an error.
- A token pipeline's checkpoint records its `tokens()` settings (`seq_len`, `documents`, `packing`, `fim`,
  `loss_mask`, `column`), and `load_state_dict` raises when they differ. A state saved with another `seq_len`
  resumed at the same step on other windows.
- A `.python` function or a `.map` that returns a tuple (or any non-dict) no longer sees a `Last.PARTIAL`
  epoch's padding, and its failures count against `to_torch(max_failures=)`: the plan trims each batch and counts
  its failures before any map or collate runs.
- With `on_error=forebay.OnError.REPLACE`, a replaced slot's `row` and `position` are the sample it holds.
- `.python(...).to_torch("cpu")` delivers torch tensors, and `.python(device="cpu")` no longer needs CUDA.
- A resume state names the data its iterator read (`state_dict()["data"]`), through `steps()`, `epoch(e)` and
  `forebay.Epochs` alike: after the dataset is indexed again with changed files, even the same names and sizes,
  `load_state_dict` raises instead of resuming on other samples.
- A `.python` lane delivers an empty batch, with the function's structure, to a rank that has no items left at a
  `Last.PARTIAL` epoch's end, so the ranks stay on the same step.
- `forebay.index.shards` raises, naming the sample, when one sample holds several image extensions (an image and
  a PNG mask) instead of keeping one of them as `image`; `image_ext=` chooses.
- With several ranks, `Budget(flush_epochs=True)` no longer gives a rank the next epoch's clips in an epoch's last
  step: a rank left without a batch there gets an empty one, so each clip is delivered once and `item_at` finds
  every delivered position.
- The image lane no longer stalls when a batch's reads outgrow the read arena (large images, such as batches of
  2048 px 16-bit TIFFs, or a small `forebay.tuning.IO(read_arena_mb=)`): the arena holds at least four batches of
  reads, and the read budget is a share of the arena actually allocated.
- A finite audio epoch with duration buckets or a budget (`pipe.epoch(e)`, `epoch_bounds`, `steps_per_epoch`)
  ended before its last batches: its bounds counted the plan's steps, not the batches the budget packs. They now
  follow the batches emitted.
- `forebay.index.shards` merged samples with the same key in different shards into one row, keeping the last
  shard's members. Each shard's samples are now rows of their own.
- Indexing video files again into the same dataset could overwrite the media index files an earlier manifest
  version used. The indexes are now named by their content, so every version keeps its own.
- The cache keeps each manifest version's entries apart, so a dataset written again at the same location is
  not read from the old version's files. Each lane counts its own position for eviction, a finished pipeline's plan
  no longer steers it, a full write queue no longer leaves files beyond the cap, entries a previous run left are
  evicted first without a plan, and streamed reads larger than an entry are not gathered in memory.
- The cache keeps the other items a merged read fetched when the plan reads them soon, at no extra request.
- A decoded-pool hit whose fill failed decodes its own read (audio), and a failed fill is filled again instead of
  failing every later hit (audio, patches, video clips).
- A GPU tensor exported with DLPack `stream=None` or `-1` is reused only after the GPU finishes the work queued on
  it; such an export no longer drops the ordering a stage set up.
- CPU stages read forebay host tensors in place: `.heatmaps()` on a CPU pipeline no longer empties the points
  tensor in the batch. `copy_to_host` checks the destination's size before taking the tensor.
- Ctrl-C inside an `Order` function no longer leaves the pipeline unusable.
- AVIF images without an `nclx` colour box take the range and matrix from the AV1 stream, and monochrome AVIFs
  decode. An audio file with one corrupt packet decodes, skipping that packet.
- Two threads opening the same dataset's manifest at once no longer corrupt its cached copy; a truncated cached
  table raises instead of panicking. MP4 clips whose packets are not in file order read the right byte range.
- A list column of more than 2^31 values raises a clear error instead of panicking. `encode_blob` rejects shuffle
  elements over 255 bytes, which its header cannot store.
- Transforms and stage specs take list arguments as torchvision code writes them
  (`forebay.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`); they raised `unhashable type: 'list'` at
  the first batch.
- `file://` URLs are local paths, `file:///C:/data` included on Windows, and a missing one raises when the dataset
  is built. URL schemes are case-insensitive (`S3://`).
- `Dataset.sql` parameters that are negative numbers are parenthesised: `10-?` with `-3` no longer starts a comment.
- `prime_for(verify=...)` withdraws the version it published when the loader check raises, not only when it fails,
  and withdraws that version even if another writer published one since.
- A `.python()` column named `failures` or `skipped` is not read as the batch's failure count.
- `to_torch("cpu:0")` (torch's name for the CPU, which Accelerate's CPU processes report) is the CPU; it raised.
- Window plans composed an epoch again each time its read-ahead into the next epoch and the consumer took turns,
  because the plan kept one composed epoch. On a 10^7-row dataset whose epoch is one window, the first batch took
  52 s and 4.4 GB, and 30,000 steps did not finish in 54 minutes. The plan keeps three epochs: 11 s and 1.9 GB to
  the first batch, 19 s for the 30,000 steps.
- An `http://` dataset served on a port could not be read on Windows: its manifest was mirrored into a local
  directory named after the URL, `:` included, which Windows refuses (os error 123). The mirror's directory name is
  valid on every platform, and the manifest and media-index caches find the home directory on Windows too.
- A prime shard read its blobs in its rows' order, so with a shuffled order each chunk of reads spanned whole
  source objects again: a 65,000-row shard of tiny blobs read 4 GB to use 1 MB. It reads them in storage order
  (280 MB in 16 ranges for the same shard).
- `priming.run(shard)` checked whether its shard was done by listing every done marker and media file of the
  prime, so a run's listings grew with the square of its shards. A worker looks up its own shard's two objects;
  the coordinator's `pending` and `commit` still list and check everything.
- The label diversity `tradeoffs()` and the plan report give each candidate compared a window's batches with the
  window's own labels, so a window that never showed half the classes still scored as diverse. It compares them
  with the plan's intended label distribution (after `where`, `rows` and the weights), and the metrics report
  `baseline` (`"plan"`, or `"window"` when no labels are known) and `missing_labels`.
- `prime_for` laid rows out from the calling rank's share of each step, then the rest in source order, so two
  ranks wrote different layouts for one plan. It lays out the global plan's epoch-0 order whichever rank calls it,
  computed with arrays rather than a Python set of every row.
- `plan_view()` of a pipeline with several lanes, such as `.image().tensor(...)` or two image columns, showed one
  lane's reads, so an estimate could miss the larger input. It reads the lanes as execution runs them: each lane's
  bytes and requests are columns of their own (`bytes_image`, `gets_tensors`, ...) and their sums are `bytes`,
  `reads`, `gets` and `fetched`.
- A checkpoint loaded into a dataset with the same rows but other values in the attributes the plan samples by,
  such as inverted labels under `where="label == 1"`, resumed on other rows. The plan fingerprint also covers
  those attributes' values (the names in `where`, and the attributes of the weights, batch rule and units), so
  such a checkpoint is refused; a moved copy still resumes.
- `prime_for` treated an image column with no recorded codec (common in packed Lance, Parquet and WebDataset
  sources) as lossless and primed JPEGs as FBZC without measuring. It now reads the codec from the first bytes of a
  few images.
- `prime_for` measured its image codec candidates on local temporary storage even when the output was on an object
  store, so it chose lossless FBZC (GPU decode, about 3.3 times JPEG's size) for an S3 output: the primed copy read
  at 3.0k images/s against 7.6k for the source read in place with a window plan. For a remote output the samples are now written to and read from that
  store, and deleted afterwards.
- A block shuffle could not merge its reads past a fixed 64 MiB group, whatever `forebay.tuning.IO(read_arena_mb=)`
  said: `Blocks(256, 16)` over ImageNet on S3 kept 0.6 requests per sample. The merge groups now follow the tuned read
  arena (0.17 requests per sample and 1.8x the rate at 1 GiB).
- Writing a large object to S3 (a primed media file, up to `file_mb`) was one PUT with a 30-second timeout and failed
  on a slow or busy link; writes above 32 MiB go up as multipart uploads.
- `prime_for` could run for an hour on a large dataset while it scored its candidate plans: counting how often pairs
  of items share a batch took time quadratic in the batch. It counts them in one pass.
- `primed_pipeline(..., reads=forebay.Reads.AUTO)` measured a pipeline whose image options need a GPU on the CPU and
  raised `RuntimeError` when the pipeline had no output device yet. It measures such a pipeline on `cuda:0`.
- `pipe.state_dict()` during a `for step, batch in pipe.epoch(e)` loop still reported the pipeline's own start, so
  a checkpoint saved with the model replayed the epoch's batches on restart. It reports the loop's progress, and
  after `load_state_dict()` the epoch that holds the saved step continues from it, with its saved stream position
  (so a skipped unreadable item is not read again), also from a pipeline derived by `to_numpy()` or `tuned()`.
  `epoch(e + 1)` right after `epoch(e)` on the same pipeline carries that position too, so consecutive epochs,
  continuous iteration and a restored checkpoint deliver the same samples.
- `Plan(rows=)` given as an Arrow table raised `TypeError` at the first `state_dict()`. Row selections are
  fingerprinted by the rows they select, so an Arrow table, an array and a list of the same rows resume each other.
  A checkpoint of a plan with `rows=` saved by an earlier pre-release does not load: its fingerprint was the list
  itself. Pass the state without its `plan` key to resume at its step.
- Point and box targets of a geometric transform on CUDA could fail with `CUDA_ERROR_ILLEGAL_ADDRESS`, depending
  on where earlier work had left the executor's parameter buffer. The kernels read each sample's transform in
  lanes past the last point, up to 4.5 kB beyond the buffer; those lanes now read the first sample's.
- A pipeline whose inputs no lane set delivers together, such as `.audio().tensor(...)`, ran and left some of them
  out of the batch. It is refused when it is built, and the message says when calling `.video()` first fixes it.
- A sizing transform after a `.map()` or another stage ran first anyway, in the decoder, so the callback saw the
  resized images. That order is refused.
- Decoder-side sizing left masks, points, boxes and other spatial targets in the source's coordinates, and
  resampled a mask read as an image column as a photo, blending its labels. The targets follow it now (see
  Added); a target column read after the sizing chain, whose crops would be unknown, is refused when the pipeline
  is built.
- `.audio().fields(...)` left the fields out of the batch. The audio lane delivers them, as the image, video and
  tensor lanes do; the patch lane refuses them.
- `pipe.stats()` and `pipe.explain()` after a `for step, batch in pipe.epoch(e)` loop raised as if the pipeline had
  never run: `epoch()` iterates a copy, whose numbers stayed with the copy. They report the most recent epoch.
- `prime_for(..., dry_run=True)` no longer opens the primed dataset it did not write (it raised
  `FileNotFoundError` after measuring).
- `explain()`'s folder-source finding measured indexing against the timed batches only, so indexing during
  start-up read as more busy cores than the machine has (115.8 on 12) and capped its estimate at 2x.
- `forebay.__version__` is the installed package's version as pip reports it (`0.1.0rc3`), not the extension's
  Cargo spelling (`0.1.0-rc.3`).
- Cores stated with `forebay.host.limits(cores=)` are the process's own share, as documented: a data-parallel GPU
  pipeline that sees several GPUs no longer divides them again among the GPUs. Two ranks on a 2-GPU T4 machine, each
  stating 4 of its 8 cores, ran 2 decode threads each and delivered 5.0k images/s between them, against 8.9k from one
  rank with all 8 cores. `forebay.host.stated_cores()` returns the stated value.
- The image lane with short-edge resizing (`forebay.ResizeShortestEdge`) rebuilt every dataset attribute on each batch to report its
  `image_size` (about 3 ms per batch on LVIS), which capped detection pipelines near 3k images/s at batch 16 on any
  machine. It reads the image sizes once. On the A100, LVIS as-is went from 3,137 to 7,532 images/s and primed + tuned from
  2,727 to 9,740, both now limited by the CPU cores.
- Reading a dataset of many local files no longer keeps every file open. A pipeline over more distinct files than
  the process's descriptor limit (65,536 by default under systemd) failed with "Too many open files" partway through
  its first epoch; each file transport now keeps at most an eighth of the limit open, up to 4,096.
- Audio resampling (the audio lane and clip audio in the video lane) computes its filter taps once per rate pair
  instead of at every output sample: a 4-second 48 kHz clip resamples about 25 times faster, so clip audio holds
  the NVDEC session's worker for milliseconds rather than a fifth of a second. The output is unchanged to within
  1e-6.

### Added

- A tuning section for a lane the pipeline does not have (for example `Tuning(image=...)` on a video pipeline)
  is reported by `Pipeline.check()` and warned about when iteration starts: it is ignored.
- `forebay.tune` warns when it is given a pipeline without an output device on a machine with a GPU: it would
  measure the CPU path, whose best settings can slow the GPU path down. Tune the pipeline as it runs, with its
  `to_torch(...)` call.
- `min_share=` on `Distinct`, `Homogeneous` and `PerBatch`: the share of planned batches that must meet the rule
  (0.95 by default).
- A dry run of `forebay.prime` estimates the output size: `PrimeReport.estimated_out_bytes` and
  `estimated_stored_bytes`, from a sample of each transcoded image column and the exact framing.

## [0.1.0rc3] - 2026-12-01

### Fixed

- Priming publishes a complete, current version or nothing. `commit` checks every shard's media file against the
  size its shard wrote, and a missing or truncated file fails the commit and puts the shard back in `pending`. The
  label table is written before the version's root, so readers never see a version without it.
- A prime's plan records the source manifest's version and each source object's identity (ETag, or a local
  file's modification time). Resuming after a source object is replaced, even by one of the same size, starts a
  new plan instead of reusing the old media. A `run` on a local source and every `commit` refuse a changed source.
- `prime(verify=)` runs before the new version is published, and a failure raises
  `forebay.priming.VerifyFailed` and leaves the previous version current.
- `prime_for(verify=)` also compares the training loader's output on the source with the primed pipeline's, for
  deterministic image lanes. `store=PrimeStore.OUTPUT` must be byte-identical, and a failure withdraws the version.
- `store=PrimeStore.OUTPUT` requires `interpolation=Interpolation.AREA`, the resize priming does. With other
  filters, the stored tensors were not the lane's.
- Without nvCOMP, `plan_prime` and `prime_for` prime a lossless image source as PNG, not JPEG. `codec=Codec.JPEG`
  still converts it.
- The release publishes each crate after its dev-dependencies, which `cargo publish` looks up on crates.io.
  0.1.0rc2 stopped at `forebay-cuda`, and its crates `forebay-image`, `-io`, `-manifest`, `-cuda`, `-encode`,
  `-engine` and `-explain` were not published at 0.1.0-rc.2.

### Added

- `PrimeReport.stored_bytes`: the media files' size, with their Arrow framing, beside the payload (`out_bytes`).

### Changed

- Dev tags (`vX.Y.Z.devN`) upload to TestPyPI, to test the upload and installing from an index without reaching
  PyPI. Release candidates and final releases still go to PyPI and crates.io.

## [0.1.0rc2] - 2026-12-01

### Added

- Wheels for Linux (x86_64, aarch64), macOS (arm64) and Windows (x64), built and checked by the release workflow.
- Continuous integration on macOS and Windows: the native dependencies, the Rust tests and the Python suite on the
  CPU paths, beside the Linux CUDA build.
- Hosted documentation at https://forebay.readthedocs.io, versioned per release.

### Changed

- The public API reference is rewritten in plain prose throughout: what each call does first, defaults and units as
  sentences, tables for options and columns.
- Release candidates are full releases, to PyPI and crates.io; pip and cargo install them only when asked. Dev tags
  build and check everything and publish nothing.
- Each upload waits for the maintainer's approval in the `pypi` and `crates-io` environments.

### Fixed

- macOS: `forebay.host.available_ram_bytes()` and `rss_bytes()` reported 0, so `forebay.tune`'s RAM budget did not
  apply. They now come from the Mach VM and task statistics.
- Linux aarch64: `forebay-cuda` did not compile (`c_char` is unsigned there).
- `geometric.apply_reference` reports an invalid role before it needs PyTorch.

## [0.1.0rc1] - 2026-12-01

The first release candidate, published to reserve the names: `forebay` on PyPI (a source distribution) and the 14
`forebay-*` crates on crates.io.

### Added

- The planner: every read of a run decided up front from a seed, deterministic and resumable on any number of GPUs,
  with weights, mixtures, balance and batch rules, window plans and explicit orders.
- Lanes for images (CPU or GPU JPEG decode, lossless FBZC on the GPU), video (NVDEC, CPU and hybrid decode), audio,
  tensors, 3D volume patches and Python stages, delivered to PyTorch, JAX, NumPy or any DLPack consumer.
- GPU-native augmentation with torchvision and timm semantics, joint geometric transforms for masks, flow, points
  and boxes, Mixup, YOLO Mosaic and landmark heatmaps.
- Indexing of data where it is (files, WebDataset shards, TFRecords, JSONL, Lance datasets, videos) into a manifest
  of byte ranges, on local disks and object stores.
- Priming: a copy of a dataset laid out and encoded for the pipeline that reads it, on one machine or sharded across
  many.
- `plan_view`, `check`, `tradeoffs`, `explain`, `ceiling` and `tune` to inspect a plan, find what limits a run and
  measure settings.
- Clip audio and tensor columns in sync with the frames shown; per-clip feature windows and whole-row tensors.

[Unreleased]: https://github.com/patricksnape/forebay/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/patricksnape/forebay/compare/v0.1.1rc1...v0.1.1
[0.1.1rc1]: https://github.com/patricksnape/forebay/compare/v0.1.0...v0.1.1rc1
[0.1.0]: https://github.com/patricksnape/forebay/compare/v0.1.0rc5...v0.1.0
[0.1.0rc5]: https://github.com/patricksnape/forebay/compare/v0.1.0rc4...v0.1.0rc5
[0.1.0rc4]: https://github.com/patricksnape/forebay/compare/v0.1.0rc3...v0.1.0rc4
[0.1.0rc3]: https://github.com/patricksnape/forebay/compare/v0.1.0rc2...v0.1.0rc3
[0.1.0rc2]: https://github.com/patricksnape/forebay/compare/1e08e9c...v0.1.0rc2
[0.1.0rc1]: https://pypi.org/project/forebay/0.1.0rc1/
