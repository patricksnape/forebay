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
| clip_wds (COCO wds, B 256) | 931/s (open_clip wds, 8 workers) | 3,290/s (x3.5; CPU JPEG decode bound) | 12,938/s (x13.9) |
| metric_learning (ImageNet-500, 64 x 4, B 256) | 1,964/s (PML + ImageFolder, 8 workers) | 12,797/s (x6.5) | 20,037/s (x10.2) |
| image_cls_timm (ImageNet-500, RandAugment + erasing + mixup) | 1,364/s (timm, 12 workers) | 11,455/s (x8.4) | 15,105/s (x11.1) |
| flow_raft (Sintel pairs + flow, B 6) | 59/s (RAFT FlowDataset, 12 workers) | 516/s (x8.8) | 797/s (x13.5) |
| ava256 (8 cameras of one capture, B 16) | 17/s (official loader, 4 workers) | 346/s (x21; AVIF in zips) | 1,037/s (x62; runs 1,007-1,316) |
| medical_monai (MSD spleen, 96^3 x 4 per volume, B 8) | 37/s (CacheDataset, 4 workers) | 1,380/s (x37; ingested volumes) | 1,224/s (window plan) |
| faces_star (300VW, 8 x 256^2 clips, B 8) | 124/s (STAR clip loader on frame JPEGs, 12 workers) | 145/s NVDEC (x1.2) | 337/s hybrid NVDEC + CPU (x2.7) |
| video_multiview (K400 val, 5 clips x 3 crops) | 307 views/s (decord, 12 workers) | 112/s; + decoded pool 302/s | ingested + pool 334/s; + hybrid 806/s (x2.6) |
| sd_kohya (COCO + LVIS tags, 13 buckets, B 8) | 328/s (kohya dataset, 12 workers) | 2,954/s (x9.0) | |
| detection_lvis (RFS + aspect grouping, B 16) | 323/s (detectron2 mapper, 12 workers) | 2,907/s (x9.0) | |

12 cores, 8 GB GPU, data page-cached where it fits (_bench.warm); each loader's median of 3 runs.
Profiles (forebay.trace + explain) per run: zoo/_bench.profile.
