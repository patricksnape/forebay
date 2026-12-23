# Guides

Each page covers one modality or feature. It starts from what the feature is for, shows the smallest
working example, and then covers the variations and the limits.

- [Getting data in](ingest.md): every way to make a source, from index files, tables, shards, TFRecord, Parquet, Lance and packs to unions, folders and S3.
- [Images](images.md): how `forebay.Image` decodes, how the sizing transforms crop and resize in the decoder, reading FBZC and PNG, letterboxes, buckets by aspect ratio, detection canvases and frame pairs.
- [Video](video.md): how `forebay.Clips` samples clips and `forebay.Video` decodes them on NVDEC or the CPU, crops them and builds multi-view batches.
- [Clips](clips.md): reading video stored as JPEG frames as clips, with `forebay.Clips(group=)` and `forebay.Image`.
- [Tensor columns](tensors.md) covers fixed-size vectors, padded sequences and tensors attached to video clips.
- [Chunked arrays](arrays.md): windows of a Zarr v3 array (climate, imaging), indexed in place, each chunk read once
  per step and kept decoded for later steps.
- [Audio](audio.md): how `forebay.Audio` resamples and forms fixed or budgeted batches.
- [Text](text.md): how `forebay.Text` tokenizes captions and tags and augments them.
- [Bring your own loader](custom-loaders.md): data no source reads, or a loader you already have: convert it once with
  `forebay.ingest.from_loader`, run it per sample with `forebay.Python`, or decode whole batches of `forebay.Bytes` in a `.map`.
- [Custom formats](custom-formats.md): a decoder in Rust, registered in forebay's build, that
  turns each row's bytes into fixed, ragged or nullable outputs, with point clouds as the worked example.
- [Language models](language-models.md): how `forebay.TokenWindows` and `forebay.Tokens` read tokenized corpora (Megatron, NumPy, datatrove)
  as shuffled, blended windows for pretraining.
- [Annotations](annotations.md): attributes you sample over, kept beside the dataset, which feed `where=`, weights and rules.
- [Transforms](augment.md): fused GPU augmentations on whole batches.
- [Custom kernels and .map](kernels.md): your own Triton or CUDA kernels and Python stages.
- [Raw pointers and streams](dlpack.md): handing batches to CuPy, your own kernels and CUDA streams.
- [Multi-GPU](multi-gpu.md): data-parallel ranks, global batches and resume.
- [Training frameworks](trainers.md): Lightning, Fabric, Accelerate, the Transformers `Trainer`, Keras 3 and JAX with Flax, each sharded by the plan and resumed from its checkpoint.
- [Before you train](before-training.md): everything known before the first step: whether the data meets the
  plan, what each step reads, the memory it will hold, and any sample or batch exactly as training will see it.
- [Can you trust the order?](plan-quality.md): how well a plan shuffles, measured against a true shuffle.
- [Querying the plan](plan-view.md): what a pipeline will read, as SQL, before any IO.
- [Logging](logging.md): how much forebay logs, where the log goes, and what is left of it after a crash.
- [Coding agents](agents.md): the Claude Code skills that convert an existing loader to forebay and make a forebay loader faster, and what to check in their results.
- [Coming from torch DataLoader](migrate-pytorch.md): how a `Dataset`, a sampler, a `DataLoader` and torchvision, timm or albumentations transforms map to forebay, and what has no counterpart.
