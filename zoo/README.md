# Loader zoo

Data loaders from other frameworks and papers, each next to the Forebay pipeline that does the same job, with a check
that they agree and a benchmark. The [example pages](../docs/examples/index.md) explain each pipeline for readers; the
READMEs here hold the exact semantics, the data and the check's figures.

Each entry `<entry>/` has:

- `README.md`: the original loader, the Forebay pipeline, the data, what the check compares, and where the two differ.
  Its "Upstream" section is written by `upstream.py`;
- `reference.py`: the original loader itself when installable, else a faithful port of the parts that decide what is
  loaded (sampler, batching, transforms), citing the source lines;
- `reference_optimized.py`: the same batch from a faster torch loader, without Forebay. `detection_yolo` and `t2v_wan`
  build theirs in `bench.py`;
- `forebay_loader.py`: the Forebay pipeline;
- `check.py`: equivalence. Exact batches where both are deterministic; otherwise distribution tests (per-class rates,
  bucket histograms, crop statistics) at stated tolerances;
- `bench.py`: the throughput, memory and first-batch comparison;
- `workers.json`: the best worker and prefetch counts of the two torch loaders on each machine the bench ran on.

Run a check with `python zoo/<entry>/check.py <dataset> [...]` (each README gives the data). The language-model entries
need the packages in `requirements-llm.txt`, in an environment of their own, and `vlm_llamafactory` those in
`requirements-llamafactory.txt`, in another.

## Entries

| entry | original loader | what the Forebay pipeline shows |
|---|---|---|
| [flickr8k_clip](flickr8k_clip/README.md) | lance-deeplearning-recipes CLIP (Flickr8k) | a Lance dataset in place, list-of-strings captions (`forebay.text.Longest`), BERT tokens |
| [cinic10_lance](cinic10_lance/README.md) | lance-deeplearning-recipes CINIC-10 | images in a plain binary Lance column, in place; string labels as category codes |
| [metric_learning](metric_learning/README.md) | pytorch-metric-learning MPerClassSampler | `Balance` + `PerBatch` in a `StorageWindow` |
| [ssl_dinov2](ssl_dinov2/README.md) | DINOv2 multi-crop transform, block masks and collate | ten `Image` sources on one column with a `random_group` each, `block_masks` |
| [scenes_vggt](scenes_vggt/README.md) | VGGT's scenes of 2 to 24 posed frames with depth | `RandomRows`, `RandomSize`, crops at a `Point`, depth and cameras that follow |
| [detection_lvis](detection_lvis/README.md) | detectron2 RepeatFactor + aspect grouping + ResizeShortestEdge / pad | `RepeatFactor`, `Homogeneous`, `ResizeShortestEdge` on a per-batch canvas, instance boxes and polygons |
| [clip_wds](clip_wds/README.md) | open_clip webdataset | tar shards in place, `forebay.Text` with text ops and a tokenizer |
| [medical_monai](medical_monai/README.md) | MONAI RandCropByPosNegLabeld | `Patches` with `Foreground`, background above an image threshold |
| [flow_raft](flow_raft/README.md) | RAFT FlowAugmentor | asymmetric `ColorJitter`, `Occlude`, vector-field targets |
| [video_multiview](video_multiview/README.md) | mmaction2 5 clips x 3 crops | `Clips(per_row=, at=Even(), views=ThreeViews)` |
| [image_cls_timm](image_cls_timm/README.md) | timm RandAugment + RandomErasing + Mixup | `RandAugment` with PIL's arithmetic, `RandomErasing`, `Mixup` |
| [sd_kohya](sd_kohya/README.md) | kohya sd-scripts buckets / repeats / captions | aspect buckets, `Resize(fit=forebay.Fit.COVER)`, repeats, caption ops |
| [faces_star](faces_star/README.md) | STAR on 300VW | clips within face tracks, `HFlip` pairs, normal `RandomAffine`, point targets on video |
| [landmarks_rwsa](landmarks_rwsa/README.md) | STAR / RwSa AlignmentDataset on WFLW | `Rows(within=)` and `CropBox` over face regions, `Heatmaps`, texture ops, BGR |
| [asr_lhotse](asr_lhotse/README.md) | Lhotse DynamicBucketingSampler | `Budget` batching with a variable batch size |
| [lerobot_pusht](lerobot_pusht/README.md) | LeRobot v3 delta_timestamps | AV1 video in place, `RowOffsets`, `Clips(at=RowTime(clamp=))`, several cameras |
| [s2v_talkverse](s2v_talkverse/README.md) | TalkVerse VideoDatasetWithContextDynamicReso | aspect buckets with crop boxes per video, clip audio in sync with the frames, a text embedding with the clip |
| [t2v_wan](t2v_wan/README.md) | musubi-tuner Wan dataset (BucketSelector, load_video, head clips) | images and videos in one plan keyed by (frames, height, width), latents whose shape varies with the key |
| [av2_cbgs](av2_cbgs/README.md) | mmdet3d CBGS | `Balance(multi=forebay.Multi.SUM)`, seven cameras, times of previous sweeps |
| [ava256](ava256/README.md) | AVA-256 SingleCaptureDataset (official) | AVIF decoding, zip members in place, tensor columns |
| [detection_yolo](detection_yolo/README.md) | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | `Pipeline.mosaic`: four images and their boxes in one sample, OpenCV's HSV |
| [mnist_from_loader](mnist_from_loader/README.md) | PyTorch MNIST example (torchvision IDX parsing) | `forebay.ingest.from_loader` for data no engine reads |
| [lm_nanogpt](lm_nanogpt/README.md) | nanoGPT `get_batch` (TinyStories, GPT-2) | `TokenWindows` and `Tokens` on `train.bin` in place |
| [lm_megatron](lm_megatron/README.md) | Megatron-Core `GPTDataset` | a Megatron shard in place, `Documents` position ids, the end-of-document loss mask |
| [sft_trl](sft_trl/README.md) | TRL `SFTTrainer` (BFD packing, completion-only loss) | `forebay.ingest.tokenize` with completion masks, `DocumentPacking` |
| [vlm_llamafactory](vlm_llamafactory/README.md) | LlamaFactory fine-tuning data for Qwen2.5-VL | `forebay.ingest.tokenize` on conversations with images, their uint8 patches, grids and position ids |
| [geo_torchgeo](geo_torchgeo/README.md) | TorchGeo Sentinel-2 segmentation (synthetic) | 4-band `uint16` TIFF via `Pixels(channels=None, dtype=DType.UINT16)`, native `HFlip` + `Normalize(scale=1.0)` |
| [weather_zarr](weather_zarr/README.md) | WeatherBench / Aurora Zarr v3 windows (synthetic) | `forebay.index.zarr` (`bytes` + `zstd`) with `Patches` along time |
| [pc_pointcept](pc_pointcept/README.md) | Pointcept ragged PLY point clouds (synthetic) | `forebay.Decoder("pointcloud", options={"intensity": True})` returning concatenated points + offsets |
| [track_cotracker](track_cotracker/README.md) | CoTracker3 dense point tracks (synthetic) | zero-Python `Video` + `Tensor("tracks", rate=12.0, role=POINTS_INDEX)` + `Tensor("vis", rate=12.0)` following `HFlip` |
| [video_sam2](video_sam2/README.md) | SAM2 video masklets + prompt points (synthetic) | `Video` + native `Tensor("mask", rate=10.0, role=MASK)` following `HFlip`, GPU centroid prompt |
| [wm_action_video](wm_action_video/README.md) | NWM / Cosmos world-model episodes (synthetic) | `Clips(offsets=, at=RowTime(clamp="episode"))`, `Fields("action", rows=RowOffsets(...))`, `Fields("state")` |

## Benchmarks

Every bench can compare five rows, each delivering the same batch to the GPU (`_bench.py`):

1. **upstream default**: the project's own loader (or the port `reference.py` holds) with its own choices of decoder,
   transforms, caching and collation;
2. **optimized torch**: the fastest loader for that batch we could write with torch and ordinary libraries, without
   Forebay;
3. **forebay default**: Forebay on the data as-is, with its automatic settings;
4. **forebay tuned**: the same with the settings `forebay.tune` measures for the machine;
5. **forebay primed**: data prepared for the pipeline (`prime_for`), and tuned.

Rows 1 and 2 get the settings that depend on the machine from a sweep on it (`_bench.best_loader`: `num_workers`,
`prefetch_factor`; the project's own values are always among those tried). A row that does not apply to an entry is
listed with the reason. `check.py` compares rows 2 and 3 with row 1. The project's commit, the lines that set its
choices and every difference of our copy are in `upstream.py`; `python zoo/upstream.py --verify` compares the links with
GitHub.

`best_loader` keeps what it finds in the entry's `workers.json`, by machine, and uses it again until the processor, cores,
torch version or the entry's loader code change. Commit the file after a run on a new machine.
`ZOO_RESWEEP=1` sweeps again.

`python zoo/run.py [entry ...]` runs the benches here, one after another. `--quick` takes shorter runs and leaves out
the tuned row of an entry that has a primed one. `bench/modal/runbook.py --steps zoo` runs them
on a Modal GPU, and `python bench/modal/zoo_tables.py RUN_DIR` prints a run's results as tables.

## Results

[Performance](../docs/performance/index.md) has the published figures, the method, the memory and first-batch tables and
what limits each path. They compare Forebay with each project's own loader. They have no optimized torch row, so they do
not show how Forebay compares with the best loader PyTorch could run.

Eighteen entries were measured on an A100. `t2v_wan`, `mnist_from_loader`, `lm_nanogpt`, `lm_megatron`, `sft_trl` and
`vlm_llamafactory` were measured on a desktop with a Ryzen 5 3600 and an RTX 2060 SUPER; their READMEs have the figures.
