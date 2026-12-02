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
| flickr8k_clip | lance-deeplearning-recipes CLIP (Flickr8k) | list-of-strings text columns; forebay.Longest; GPU bilinear is not torchvision's (the loader resizes on the CPU) |
| cinic10_lance | lance-deeplearning-recipes CINIC-10 | plain binary columns of legacy Lance files read in place; category codes follow sorted values (they followed row order, so a primed dataset recoded labels) |
| metric_learning | pytorch-metric-learning MPerClassSampler | PerBatch repeats / top-ups; window residency |
| detection_lvis | detectron2 RepeatFactor + aspect grouping + ResizeShortestEdge / pad | RepeatFactor absolute; crop=forebay.Crop.SHORT_EDGE (per-batch canvas); instance masks (batch crop / flip, crop_points) |
| clip_wds | open_clip webdataset | text column + ops, compressed manifests |
| medical_monai | MONAI RandCropByPosNegLabeld | background image_threshold |
| flow_raft | RAFT FlowAugmentor | asymmetric jitter, Occlude |
| video_multiview | mmaction2 5 clips x 3 crops | UnitTable.multiview |
| image_cls_timm | timm RandAugment + RandomErasing + Mixup | RandomAffine, RandAugment (PIL-exact, Triton), erasing modes, Mixup |
| sd_kohya | kohya sd-scripts buckets / repeats / captions | crop=forebay.Crop.COVER; partial batches (budget flush) |
| faces_star | STAR on 300VW | HFlip pairs, normal affine, video points, pixel-index points |
| landmarks_rwsa | STAR / RwSa AlignmentDataset on WFLW | heatmaps (+ contour heatmaps), BoxBlur, RandomNoise, gamma ranges, Occlude boxes / fill, BGR, clip units; edge maps not done |
| asr_lhotse | Lhotse DynamicBucketingSampler | budget batching (variable B) |
| lerobot_pusht | LeRobot v3 delta_timestamps | AV1, videos in place, offsets, unit clamp, several video columns (cameras) |
| s2v_talkverse | TalkVerse VideoDatasetWithContextDynamicReso | aspect buckets with per-video crop boxes, clip audio in sync with the frames, whole-row text embedding with the clip |
| av2_cbgs | mmdet3d CBGS | Balance(multi=forebay.Multi.SUM); sweep point clouds open |
| ava256 | AVA-256 SingleCaptureDataset (official) | AVIF decode (libdav1d + libavif YUV -> RGB), zip members in place |
| detection_yolo | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | Pipeline.mosaic (cross-sample composition, OpenCV HSV port); CopyPaste / MixUp open |

## Throughput (bench.py per entry)
Every entry also measures three loaders delivering the same batch to the GPU (zoo/_bench.py):
1. the canonical loader (its framework's own pipeline, torch DataLoader at its best num_workers);
2. forebay on the data as-is ("don't change your data, just load it": indexed in place, defaults);
3. forebay primed for the pipeline (prime_for) and tuned for the machine (forebay.tune).

| entry | canonical | forebay as-is | primed + tuned |
|---|---|---|---|
| clip_wds (COCO wds, B 256) | 889/s (open_clip wds, 8 workers) | 3,315/s (x3.7; CPU JPEG decode bound) | 11,392/s (x12.8; antialiased bicubic as open_clip, forebay.Tokenizer; bilinear was 13,183/s) |
| flickr8k_clip (Flickr8k Lance, 128 x 128 + bert-base-cased, B 32; machine under load) | 781/s (recipe, Lance take + OpenCV, 8 workers) | 4,622/s (x5.9; CPU JPEG decode bound) | 14,738/s (x18.9) |
| cinic10_lance (CINIC-10 Lance test split, B 64; machine under load) | 9,683/s (recipe, Lance take + PIL, 12 workers) | 83,593/s (x8.6; in place) | 89,717/s (x9.3) |
| metric_learning (ImageNet-500, 64 x 4, B 256) | 1,567/s (PML + ImageFolder, 12 workers) | 12,635/s (x8.1) | 19,623/s (x12.5) |
| image_cls_timm (ImageNet-500, RandAugment + erasing + mixup) | 1,358/s (timm, 12 workers) | 11,228/s (x8.3) | 17,772/s (x13.1) |
| flow_raft (Sintel pairs + flow, B 6) | 58/s (RAFT FlowDataset, 12 workers) | 640/s (x11.1) | 1,110/s (x19.2) |
| ava256 (8 cameras of one capture, B 16) | 16/s (official loader, 4 workers) | 299/s (x19; AVIF in zips) | 1,162/s (x73) |
| medical_monai (MSD spleen, 96^3 x 4 per volume, B 8) | 33/s (CacheDataset, 4 workers) | 1,227/s (x37; ingested volumes) | 1,174/s (window plan) |
| faces_star (300VW, 8 x 256^2 clips, B 8) | 116/s (STAR clip loader on frame JPEGs, 12 workers) | 146/s NVDEC (x1.3); 334/s hybrid NVDEC + CPU (x2.9) | 1,674/s per-track cropped videos (x14); 1,256/s on STAR's own JPEG frames (x11) |
| landmarks_rwsa (WFLW faces, 256^2 + 98 heatmaps, B 32) | 309/s (RwSa AlignmentDataset, 12 workers; 330/s without edge maps) | 10,362/s (x34; 9,736/s with contour heatmaps) | 13,962/s tuned (x45; no prime: boxes in source pixels) |
| video_multiview (K400 val, 5 clips x 3 crops) | 298 views/s (decord, 12 workers) | 112/s; + decoded pool 307/s | ingested + pool 337/s; + hybrid 788/s (x2.6) |
| detection_yolo (LVIS val2017, imgsz 640, Mosaic + perspective + HSV + flip, B 16) | 416/s (ultralytics YOLODataset, 4 workers) | 2,890/s (x6.9; CPU JPEG decode bound) | 4,179/s (x10.1; FBZC at 640, GPU decode) |
| asr_lhotse (LibriSpeech 100 h, 16 kHz, 200 s budget batches) | 1,030/s (Lhotse DynamicBucketingSampler + collate_audio, 12 workers) | 2,477/s (x2.4; FLAC decode) | 2,613/s tuned (x2.5; data 13 GB > page cache) |
| lerobot_pusht (pusht, 2 x 96^2 frames + state + 16-step actions, B 64) | 950/s (LeRobot __getitem__ path ported: PyAV seek + decode per sample, 8 workers) | 29,092/s (x30.6; AV1 in place, CPU decode; was 2,741 before the per-video timeline, 2026-11-27) | 29,021/s tuned (forebay.tune keeps the defaults) |
| s2v_talkverse (145 x 720p-bucket frames + 16 kHz audio + text embedding + reference frame, B 1) | 0.46/s (TalkVerse dataset, 3 workers) | 5.36/s (x11.5; CPU decode; NVDEC 1 session 3.04/s) | 5.47/s primed (x11.8; source size, measured GOP) |
| av2_cbgs (AV2 val, 7 ring cameras at 256 x 512, CBGS, B 4) | 38/s (mmdet3d path ported: CBGS + cv2 multi-view load, 12 workers) | 241/s (x6.4; 7 image lanes, 2 decode threads each) | |
| sd_kohya (COCO + LVIS tags, 13 buckets, B 8) | 346/s (kohya dataset, 8 workers) | 2,582/s (x7.5) | 5,334/s (x15.4; JPEG at 736) |
| detection_lvis (RFS + aspect grouping, B 16) | 331/s (detectron2 mapper, 12 workers) | 2,791/s (x8.4) | 3,862/s (x11.7; JPEG at 800 / 1333) |

Priming alone vs priming + tuning: image_cls_timm, clip_wds and flow_raft also run the primed dataset with the
default settings ("forebay primed"). One run (2026-12-02), same machine:

| entry | as-is | primed | primed + tuned | tuning |
|---|---|---|---|---|
| image_cls_timm | 12,548/s | 13,949/s | 13,148/s | loader.threads=6 (noise) |
| clip_wds | 4,524/s | 11,887/s | 11,896/s | none measurable |
| flow_raft | 604/s | 360/s | 1,171/s | tensor.local_staged_mb=4 (the default 8 MiB is slower than as-is here) |

### Memory and time to the first batch

RAM: peak PSS over the loader's process tree (DataLoader workers and their shared memory counted
once, pinned host memory included, the page cache - the dataset - excluded), as added over the
moment the loader started (the interpreter, libraries and CUDA context are there for everyone).
VRAM: peak NVML per-process GPU memory over the same tree, also as added. First batch: seconds
from building the loader to its first batch, warm (median; the first run in a process, with worker
start-up and kernel compiles, is in the bench output as "cold").

| entry | canonical: RAM / VRAM / first batch | forebay as-is | forebay primed + tuned |
|---|---|---|---|
| clip_wds | +4.8 GB / +0.3 GB / 2.4 s | +1.2 / +0.8 / 0.45 s (13.7 s cold: open_clip's tokenizer processes start) | +0.7 / +1.3 / 0.42 s (forebay.Tokenizer) |
| flickr8k_clip | +0.3 / +0.0 / 0.62 s | +0.1 / +0.1 / 0.06 s | +0.2 / +0.0 / 0.90 s (tokenizer worker processes start) |
| cinic10_lance | +0.2 / +0.0 / 0.39 s | +0.1 / +0.0 / 0.11 s | +0.0 / +0.0 / 0.10 s |
| metric_learning | +2.1 / +0.3 / 2.4 s | +1.6 / +0.7 / 1.2 s | +1.4 / +0.4 / 0.95 s |
| image_cls_timm | +2.1 / +0.4 / 2.8 s | +0.6 / +1.1 / 0.41 s (+0.7 VRAM the run before: open) | +0.3 / +0.4 / 0.26 s |
| flow_raft | +1.4 / +0.1 / 1.7 s | +0.5 / +0.3 / 0.31 s | +0.5 / +0.3 / 0.28 s |
| ava256 | +8.6 / +0.8 / 19.7 s | +2.0 / +2.4 / 1.4 s | +2.0 / +2.0 / 1.4 s |
| medical_monai | +2.6 / +0.1 / 14.3 s | +1.5 / +0.6 / 0.74 s | +2.7 / +0.6 / 0.93 s (window plan; was +5.6: the pool now stops at the data size) |
| faces_star | +1.9 / +0.1 / 1.4 s | +0.4 / +0.6 / 0.29 s (hybrid) | +0.3 / +0.5 / 0.12 s (cropped videos); +0.2 / +0.2 / 0.12 s (JPEG frames) |
| landmarks_rwsa | +2.3 / +0.2 / 2.25 s | +0.3 / +0.3 / 0.11 s | +0.3 / +0.0 / 0.11 s |
| video_multiview | +2.0 / +0.0 / 2.0 s | +0.3 / +0.6 / 0.5 s | +0.3 / +1.2 / 0.24 s (hybrid) |
| detection_yolo | +0.8 / +0.0 / 0.40 s | +0.1 / +0.1 / 0.10 s | +0.4 / +0.2 / 0.11 s |
| asr_lhotse | +0.4 / +0.0 / 0.38 s | +0.2 / +0.0 / 0.07 s (was +3.0 / +0.9 / 1.66 s) | +0.2 / +0.0 / 0.07 s |
| lerobot_pusht | +0.4 / +0.0 / 0.77 s | +0.0 / +0.0 / 0.05 s (was +0.7: every clip in flight parsed its own copy of the video's index) | +0.0 / +0.0 / 0.05 s |
| s2v_talkverse | +13.5 / +2.8 / 7.44 s | +0.1 / +2.3 / 0.70 s (CPU decode; NVDEC +7.0 VRAM) | +0.1 / +2.4 / 0.68 s |
| av2_cbgs | +0.8 / +0.0 / 1.63 s | +0.9 / +0.2 / 0.61 s | |
| sd_kohya | +1.0 / +0.0 / 0.60 s | +1.2 / +0.2 / 0.28 s (bucket plan: a 256 MiB window, 4 pools resident) | +0.3 / +0.1 / 0.13 s |
| detection_lvis | +0.8 / +0.1 / 0.97 s | +1.0 / +0.3 / 0.45 s (window plan: 4 x 128 MiB pools) | +1.0 / +0.3 / 0.43 s |

forebay adds less RAM than the canonical loader where its workers carry heavy state (CLIP 6x,
AVA 4x, image_cls 4x, RAFT 3x, faces / multiview 7-20x), about the same for the light loaders
(metric, LVIS, kohya: forebay's staging starts at the batch's output size and grows to the
high-water need; the local read arena is sized to the batches in flight); it trades some VRAM
(decode buffers, output pools, a prefetched batch: +0.2 to +2.4 GB) and reaches its first batch
sooner everywhere warm. Open: kohya's bucket-plan window (as-is +1.2 GB); image_cls as-is VRAM (+0.7 to +1.1 GB between runs).

12 cores, 8 GB GPU, data page-cached where it fits (_bench.warm); each loader's median of 3 runs
(2026-11-27; ava256 from 2026-11-26: its official loader at 4 workers (+8.6 GB) plus the warmed
capture exceeded the bench's memory cap this time. Its 16/s is from earlier runs; cameras lack 0-7
of 5,022 frames upstream, which that loader reports as failed members: ava256/README.md).
Profiles (forebay.trace + explain) per run: zoo/_bench.profile.

## Bottlenecks (what limits each path, and what to check on another machine)
Measured 2026-11-27 on this box: Ryzen 5 3600 (6 cores / 12 threads), RTX 2060 SUPER (8 GB,
1 NVDEC, no NVJPG), PCIe 3 x16 (~12 GB/s pinned). Per path: CPU cores used (process tree CPU time /
wall), GPU SM busy and host -> GPU PCIe rate (NVML), and per-thread busy share from the trace
(`ZOO_PROFILE_ONLY=1 python zoo/<entry>/bench.py ...` prints a `resources:` line per profile;
thread shares: forebay.trace JSON, a thread kind near 100% binds; `exec.retire` busy = the
executor's GPU work is outstanding). "Threads-bound": the as-is default of 6 decode threads is busy
while cores are left; "CPU-bound": the cores are saturated.

| entry / path | limit | evidence | levers |
|---|---|---|---|
| clip_wds as-is | decode threads (CPU JPEG) | 6.9 of 12 cores, 6 threads 100%, GPU 22% | threads (tuned), prime |
| clip_wds primed | GPU + PCIe, then the map thread | SM 80%, H2D 7.9 GB/s, executor work outstanding 97%; map thread 96% (Rust tokenizer 15 ms + augment 6 ms per batch of 256) | a faster GPU / PCIe 4; then forebay.Tokenizer(threads=2) |
| flickr8k_clip as-is / primed | CPU-bound (full-size JPEG) / the map thread | 10.8 / 3.8 of 12 cores; primed: Text 1.7 ms per batch on the consumer | prime (done); jpeg=forebay.Jpeg.GPU; tokenizer threads |
| cinic10_lance as-is / primed | per-batch host time at B 64 | 3.6 / 2.0 of 12 cores, GPU 6 / 43%, decode threads 6% busy primed; stages on the consumer about 1/3 of the wait | fewer, larger batches; fewer stages on the consumer |
| metric_learning as-is / primed | threads / CPU-bound (JPEG) | 6.6 / 11.5 of 12 cores, GPU 23 / 31% | nvJPEG on a hardware JPEG engine (A100, H100), more cores |
| image_cls_timm as-is / primed | threads / CPU-bound (JPEG) | 7.5 / 11.3 cores, GPU 35 / 60% | as metric |
| sd_kohya as-is / primed | threads / CPU-bound (JPEG) | 6.8 / 10.9 cores, GPU 28 / 42% | as metric |
| landmarks_rwsa as-is / tuned | threads / CPU-bound (JPEG) | 7.4 / 11.0 cores, GPU 60% | as metric |
| detection_lvis as-is / primed | CPU-bound at the physical cores (JPEG at 800 x 1333) | 6 threads 92-94%, 6.7 cores; 9 or 12 threads no faster (SMT adds nothing at this size), forebay.tune keeps 6 | as metric |
| av2_cbgs | CPU-bound (7 large camera JPEGs per sample, 7.4 ms each) | 11.0 of 12 cores, GPU 9% | as metric; prime at the training size |
| ava256 as-is / primed | CPU-bound (AVIF / JPEG decode) | 10.7 / 10.2 cores, 12 threads 87-97% | more cores; primed JPEG -> nvJPEG engine |
| asr_lhotse | CPU-bound (FLAC decode) | 6.3 cores at 6 threads, 11.4 tuned, GPU 17% | more cores; PCM storage decodes ~10x cheaper at ~2x bytes |
| flow_raft as-is | CPU PNG decode | 12 threads 100% | FBZC (explain suggests it): the primed path |
| flow_raft primed | GPU (augment, warp kernels) + PCIe | SM 71%, executor work outstanding 74%, H2D 7.6 GB/s; decoders 14%, consumer 30% | a faster GPU / PCIe 4 |
| detection_yolo as-is | threads (CPU JPEG) | 7.2 cores, 6 threads 100% | threads, prime |
| detection_yolo primed | GPU (mosaic + resize), then the consumer thread | SM 75%, executor work outstanding 99%; consumer thread 78%; decoders 35% | a faster GPU; then the mosaic stage's host work |
| medical_monai plain | GPU (nvCOMP decompress + patch gather) | SM 69%; the IO loop waits 67% of the time for a staging region (they return when their GPU work retires); patch workers 24% busy, reads 9 ms per step with 4 in flight; 42.8 chunks per patch | a faster GPU; larger chunks (fewer, bigger decompress frames) |
| medical_monai window plan | window reads (a volume read whole per window) | each step waits 26 ms for its window (several in flight); staging never waits; SM 61% | larger / earlier window prefetch; plain per-patch reads are faster here (page-cached volumes) |
| faces_star NVDEC | the NVDEC engine | 3 sessions 100%; 3, 5 or 8 sessions all 145/s (NVML's decoder % reads ~30% at saturation here: not a saturation signal) | more engines (A100: 5 NVDEC; raise sessions); hybrid |
| faces_star hybrid / cropped videos | NVDEC + CPU decoders both saturated | 3 sessions and 6 CPU workers ~100% | as above; more cores |
| video_multiview | the NVDEC engine (+ CPU in hybrid) | 3 sessions 100%, 0.4 cores; hybrid 6.6 cores | as faces |
| lerobot_pusht | CPU-bound (AV1 decode, libdav1d; Turing NVDEC has no AV1) | 8.1 of 12 cores, GPU 21-25%. Was per-clip planning: every clip re-sorted the 25,650-frame video's timeline 6 times and the clips started at once each parsed the index (2.7k/s, +0.7 GB); now one timeline and one parse per video | NVDEC AV1 (Ampere+: A100), more cores |

On a machine with a hardware JPEG engine and more GPU, the CPU-bound group (metric, image_cls,
kohya, RWSA, LVIS, AV2, AVA, CLIP / YOLO as-is) is where the lever is: batched nvJPEG on the engine
(today's per-image nvJPEG is slower than the CPU here) and the core count per GPU. The GPU / PCIe
group (CLIP, RAFT and YOLO primed, medical) will move to their next limit, named in the table. The
video group needs the session count raised to the engine count.

### PCIe and object storage (2026-11-27)
- PCIe: the tensor lane (latents, page-cached) delivers 12.3 GB/s = 94% of pinned H2D (13.1) at
  4.5 cores; 89% of that CPU is the kernel's page cache -> pinned copy (~3.2 GB/s per core, this
  box's measured page-cache ceiling: 19.4 GB/s). Filling PCIe 4 (~25 GB/s) this way takes ~8 cores:
  on the A100 box check cores per GPU and DRAM bandwidth, or skip the copy (GPUDirect Storage).
- S3 (local rustfs + 20 ms netem; no TLS): every lane runs at the store's limit (raw boto3 GETs
  peak at ~300/s for 230 KB ranges, forebay's audio reads 322/s); forebay.tune finds +3 to +23%
  (tensors 102 -> 124/s: remote_window, part size, one IO thread), video is NVDEC-bound (114/s
  S3 = local). The lever is fewer, larger reads, as explain says: images global shuffle 2,387/s,
  shuffle=forebay.Runs(64) 7,828/s (local defaults 7.4-9.4k); prime in plan order (0.02-0.04 GETs per
  sample). Real S3 (TLS CPU per GB, per-prefix request limits) is still a check for the A100 box.
