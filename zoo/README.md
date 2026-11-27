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
| detection_lvis | detectron2 RepeatFactor + aspect grouping + ResizeShortestEdge / pad | RepeatFactor absolute; crop="short_edge" (per-batch canvas); instance masks (batch crop / flip, crop_points) |
| clip_wds | open_clip webdataset | text column + ops, compressed manifests |
| medical_monai | MONAI RandCropByPosNegLabeld | background image_threshold |
| flow_raft | RAFT FlowAugmentor | asymmetric jitter, Occlude |
| video_multiview | mmaction2 5 clips x 3 crops | UnitTable.multiview |
| image_cls_timm | timm RandAugment + RandomErasing + Mixup | RandomAffine, RandAugment (PIL-exact, Triton), erasing modes, Mixup |
| sd_kohya | kohya sd-scripts buckets / repeats / captions | crop="cover"; partial batches (budget flush) |
| faces_star | STAR on 300VW | HFlip pairs, normal affine, video points, pixel-index points |
| landmarks_rwsa | STAR / RwSa AlignmentDataset on WFLW | heatmaps (+ contour heatmaps), BoxBlur, RandomNoise, gamma ranges, Occlude boxes / fill, BGR, clip units; edge maps not done |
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
| clip_wds (COCO wds, B 256) | 893/s (open_clip wds, 8 workers) | 3,322/s (x3.7; CPU JPEG decode bound) | 13,183/s (x14.8; 12,362/s with forebay.Tokenizer instead of open_clip's in 4 processes) |
| metric_learning (ImageNet-500, 64 x 4, B 256) | 1,618/s (PML + ImageFolder, 8 workers) | 12,351/s (x7.6) | 19,952/s (x12.1) |
| image_cls_timm (ImageNet-500, RandAugment + erasing + mixup) | 1,351/s (timm, 8 workers) | 12,249/s (x9.1) | 19,045/s (x14.1) |
| flow_raft (Sintel pairs + flow, B 6) | 57/s (RAFT FlowDataset, 12 workers) | 626/s (x11.0) | 1,133/s (x19.9) |
| ava256 (8 cameras of one capture, B 16) | 16/s (official loader, 4 workers) | 299/s (x19; AVIF in zips) | 1,162/s (x73) |
| medical_monai (MSD spleen, 96^3 x 4 per volume, B 8) | 28/s (CacheDataset, 4 workers) | 1,224/s (x44; ingested volumes) | 1,221/s (window plan) |
| faces_star (300VW, 8 x 256^2 clips, B 8) | 95/s (STAR clip loader on frame JPEGs, 8 workers) | 148/s NVDEC (x1.6); 343/s hybrid NVDEC + CPU (x3.6) | 1,544/s per-track cropped videos (x16); 1,380/s on STAR's own JPEG frames (x15) |
| landmarks_rwsa (WFLW faces, 256^2 + 98 heatmaps, B 32) | 360/s (RwSa AlignmentDataset, 8 workers; 368/s without edge maps) | 10,121/s (x28; 9,940/s with contour heatmaps) | 13,711/s tuned (x38, 12 threads; no bake: boxes in source pixels) |
| video_multiview (K400 val, 5 clips x 3 crops) | 264 views/s (decord, 12 workers) | 112/s; + decoded pool 311/s | ingested + pool 337/s; + hybrid 768/s (x2.9) |
| detection_yolo (LVIS val2017, imgsz 640, Mosaic + perspective + HSV + flip, B 16) | 477/s (ultralytics YOLODataset, 8 workers) | 2,763/s (x5.8; CPU JPEG decode bound) | 4,173/s (x8.8; FBZC at 640, GPU decode) |
| asr_lhotse (LibriSpeech 100 h, 16 kHz, 200 s budget batches) | 1,021/s (Lhotse DynamicBucketingSampler + collate_audio, 12 workers) | 2,393/s (x2.3; FLAC decode, 6 threads) | 2,483/s tuned (x2.4; data 13 GB > page cache) |
| lerobot_pusht (pusht, 2 x 96^2 frames + state + 16-step actions, B 64) | 937/s (LeRobot __getitem__ path ported: PyAV seek + decode per sample, 8 workers) | 2,837/s (x3.0; AV1 in place, CPU decode) | |
| av2_cbgs (AV2 val, 7 ring cameras at 256 x 512, CBGS, B 4) | 39/s (mmdet3d path ported: CBGS + cv2 multi-view load, 12 workers) | 236/s (x6.0; 7 image lanes, 2 decode threads each) | |
| sd_kohya (COCO + LVIS tags, 13 buckets, B 8) | 291/s (kohya dataset, 12 workers) | 3,022/s (x10.4) | 5,220/s (x17.9; JPEG at 736, 12 threads) |
| detection_lvis (RFS + aspect grouping, B 16) | 317/s (detectron2 mapper, 8 workers) | 3,129/s (x9.9) | 3,729/s (x11.8; JPEG at 800 / 1333) |

### Memory and time to the first batch

RAM: peak PSS over the loader's process tree (DataLoader workers and their shared memory counted
once, pinned host memory included, the page cache - the dataset - excluded), as added over the
moment the loader started (the interpreter, libraries and CUDA context are there for everyone).
VRAM: peak NVML per-process GPU memory over the same tree, also as added. First batch: seconds
from building the loader to its first batch, warm (median; the first run in a process, with worker
start-up and kernel compiles, is in the bench output as "cold").

| entry | canonical: RAM / VRAM / first batch | forebay as-is | forebay baked + tuned |
|---|---|---|---|
| clip_wds | +4.8 GB / +0.3 GB / 2.4 s | +1.1 / +0.8 / 0.5 s (13.4 s cold: open_clip's tokenizer processes start) | +0.8 / +1.2 / 0.5 s (forebay.Tokenizer, block plan Window(pool_mb=128)) |
| metric_learning | +1.6 / +0.3 / 1.9 s | +1.5 / +0.8 / 1.2 s | +1.3 / +0.4 / 0.9 s |
| image_cls_timm | +2.6 / +0.4 / 3.0 s | +0.6 / +0.7 / 0.4 s (+0.2 VRAM with a bfloat16 augment output) | +0.7 / +0.4 / 0.45 s |
| flow_raft | +1.4 / +0.1 / 1.8 s | +0.5 / +0.3 / 0.3 s | +0.5 / +0.3 / 0.3 s |
| ava256 | +8.6 / +0.8 / 19.7 s | +2.0 / +2.4 / 1.4 s | +2.0 / +2.0 / 1.4 s |
| medical_monai | +2.6 / +0.1 / 13.4 s | +1.5 / +0.6 / 0.75 s | +2.8 / +0.6 / 1.31 s (window plan; was +5.6: the pool now stops at the data size) |
| faces_star | +1.4 / +0.0 / 0.8 s | +0.4 / +0.7 / 0.25 s (hybrid) | +0.2 / +0.4 / 0.13 s (cropped videos); +0.2 / +0.2 / 0.12 s (JPEG frames) |
| landmarks_rwsa | +1.8 / +0.1 / 1.2 s | +0.3 / +0.3 / 0.11 s | +0.3 / +0.0 / 0.11 s |
| video_multiview | +2.2 / +0.0 / 1.9 s | +0.3 / +0.6 / 0.5 s | +0.3 / +1.5 / 0.25 s (hybrid) |
| detection_yolo | +1.5 / +0.0 / 0.64 s | +0.1 / +0.1 / 0.10 s | +0.2 / +0.2 / 0.09 s |
| asr_lhotse | +0.4 / +0.0 / 0.44 s | +0.4 / +0.0 / 0.17 s (was +3.0 / +0.9 / 1.66 s) | +0.4 / +0.0 / 0.17 s |
| lerobot_pusht | +0.4 / +0.0 / 0.79 s | +0.7 / +0.0 / 0.67 s (256 MiB resident read arena; open) | |
| av2_cbgs | +0.8 / +0.0 / 1.62 s | +0.9 / +0.2 / 0.63 s | |
| sd_kohya | +0.9 / +0.0 / 0.72 s | +1.2 / +0.1 / 0.57 s (bucket plan: a 256 MiB window, 4 pools resident) | +1.1 / +0.0 / 0.56 s |
| detection_lvis | +0.7 / +0.1 / 0.77 s | +1.0 / +0.3 / 0.55 s (window plan: 4 x 128 MiB pools) | +1.0 / +0.2 / 0.54 s |

forebay adds less RAM than the canonical loader where its workers carry heavy state (CLIP 6x,
AVA 4x, image_cls 4x, RAFT 3x, faces / multiview 7-20x), about the same for the light loaders
(metric, LVIS, kohya: forebay's staging starts at the batch's output size and grows to the
high-water need; the local read arena is sized to the batches in flight); it trades some VRAM
(decode buffers, output pools, a prefetched batch: +0.2 to +2.4 GB) and reaches its first batch
sooner everywhere warm. Open: medical's window arena on page-cached data; image_cls as-is VRAM.

12 cores, 8 GB GPU, data page-cached where it fits (_bench.warm); each loader's median of 3 runs
(2026-11-26; ava256's official loader 16/s from earlier runs: this one hit members missing from
the local capture copy and ran 10/s).
Profiles (forebay.trace + explain) per run: zoo/_bench.profile.
