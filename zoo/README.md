# Loader zoo

Canonical data loaders from other frameworks and papers, each next to the forebay pipeline that
does the same job, with a check that they agree. The point is coverage: an entry that cannot be
written in forebay, or only approximately, is a gap to close in forebay.

Each entry `<domain>/`:
- `README.md`: the canonical loader, its exact semantics (with source links), the forebay spec,
  what the check compares, and the gaps found;
- `reference.py`: the canonical loader itself when installable, else a faithful port of the parts
  that decide what is loaded (sampler, batching, transforms), citing the source lines;
- `forebay_loader.py`: the forebay pipeline;
- `check.py`: equivalence. Exact batches where both are deterministic; otherwise distribution
  tests (per-class rates, bucket histograms, crop statistics) at stated tolerances.

Run an entry: `python zoo/<domain>/check.py <dataset> [...]` (each README gives the data).

## Entries
| entry | canonical | forebay gaps found (fixed unless noted) |
|---|---|---|
| metric_learning | pytorch-metric-learning MPerClassSampler | PerBatch repeats / top-ups; window residency |
| detection_lvis | detectron2 RepeatFactor + aspect grouping + ResizeShortestEdge / pad | RepeatFactor absolute; crop="short_edge" (per-batch canvas); masks open |
| clip_wds | open_clip webdataset | text column + ops, compressed manifests |
| medical_monai | MONAI RandCropByPosNegLabeld | background image_threshold |
| flow_raft | RAFT FlowAugmentor | asymmetric jitter, Occlude |
| video_multiview | mmaction2 5 clips x 3 crops | UnitTable.multiview |
| image_cls_timm | timm RandAugment + RandomErasing + Mixup | RandomAffine, RandAugment (PIL-exact, Triton), erasing modes, Mixup |
| sd_kohya | kohya sd-scripts buckets / repeats / captions | crop="cover"; partial batches (budget flush) |
| faces_star | STAR on 300VW | HFlip pairs, normal affine, video points; texture ops open |
| asr_lhotse | Lhotse DynamicBucketingSampler | budget batching (variable B) |
| lerobot_pusht | LeRobot v3 delta_timestamps | AV1, videos in place, offsets, unit clamp, several video columns (cameras) |
| av2_cbgs | mmdet3d CBGS | Balance(multi="sum"); sweep point clouds open |
| ava256 | AVA-256 SingleCaptureDataset (official) | AVIF decode (libdav1d + libavif YUV -> RGB), zip members in place |
| detection_yolo | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | Pipeline.mosaic (cross-sample composition, OpenCV HSV port); CopyPaste / MixUp open |

## Throughput (bench.py per entry)
Every entry also measures three loaders delivering the same batch to the GPU (zoo/_bench.py):
1. the canonical loader (its framework's own pipeline, torch DataLoader at its best num_workers);
2. forebay on the data as-is ("don't change your data, just load it": indexed in place, defaults);
3. forebay baked for the pipeline (bake_for) and tuned for the machine (fb.tune).

| entry | canonical | forebay as-is | baked + tuned |
|---|---|---|---|
| clip_wds (COCO wds, B 256, 12 cores, 8 GB GPU) | 871/s (open_clip wds, 8 workers) | 3,686/s (x4.2) | 5,026/s (x5.8) |
| metric_learning (ImageNet-500 train, 64 x 4, B 256) | 1,523/s (PML + ImageFolder, 12 workers) | 11,405/s (x7.5) | 12,566/s (x8.3; JPEG chosen by measurement) |
