# Guides

One page per modality or feature. Each starts from what the feature is for, shows the smallest
working example, then the variations and the limits.

- [Getting data in](ingest.md): every way to make a source: index files, tables, shards, TFRecord, Parquet, Lance, packs, unions, folders, S3.
- [Images](images.md): `Pipeline.image`: crop modes, JPEG decoders, resize, FBZC / PNG, letterbox, aspect buckets, detection canvases, frame pairs.
- [Video](video.md): `Pipeline.video`: NVDEC / CPU decode, clip sampling, crops, multi-view.
- [Clips](clips.md): video stored as JPEG frames, read as clips (`forebay.Clips`).
- [Audio](audio.md): `Pipeline.audio`: resampling, fixed and budgeted batches.
- [Text](text.md): `Pipeline.text`: tokenizing captions and tags, with caption and tag augmentation.
- [Annotations](annotations.md): attributes you sample over, kept beside the dataset, feeding `where=`, weights and rules.
- [Augmentation](augment.md): fused GPU augmentations on whole batches.
- [Custom kernels and .map](kernels.md): your own Triton / CUDA kernels and Python stages.
- [Raw pointers and streams](dlpack.md): handing batches to CuPy, your own kernels and CUDA streams.
- [Multi-GPU](multi-gpu.md): data-parallel ranks, global batches and resume.
- [Querying the plan](plan-view.md): what a pipeline will read, as SQL, before any IO.
- [Coming from torch DataLoader](migrate-pytorch.md): how a `Dataset`, sampler, `DataLoader` and torchvision / timm / albumentations transforms map to forebay, and what has no counterpart.
