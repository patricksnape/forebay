# Loader zoo

Canonical data loaders from other frameworks and papers, each next to the forebay pipeline that
does the same job, with a check that they agree. The point is coverage: an entry that cannot be
written in forebay, or only approximately, is a gap to close in forebay.

Each entry `<domain>/`:
- `README.md`: the canonical loader, its exact semantics (with source links), the forebay spec,
  what the check compares, and the gaps found;
- `reference.py`: the canonical loader itself when installable, else a faithful port of the parts
  that decide what is loaded (sampler, batching, transforms), citing the source lines;
- `reference_optimized.py`: the same batch from a faster torch loader, without forebay;
- `forebay_loader.py`: the forebay pipeline;
- `check.py`: equivalence. Exact batches where both are deterministic; otherwise distribution
  tests (per-class rates, bucket histograms, crop statistics) at stated tolerances.

Run an entry: `python zoo/<domain>/check.py <dataset> [...]` (each README gives the data). The language-model
entries need the packages in `requirements-llm.txt`, in an environment of their own.

## Entries
| entry | canonical | forebay gaps found (fixed unless noted) |
|---|---|---|
| flickr8k_clip | lance-deeplearning-recipes CLIP (Flickr8k) | list-of-strings text columns; forebay.text.Longest; GPU bilinear is not torchvision's (the loader resizes on the CPU) |
| cinic10_lance | lance-deeplearning-recipes CINIC-10 | plain binary columns of legacy Lance files read in place; category codes follow sorted values (they followed row order, so a primed dataset recoded labels) |
| metric_learning | pytorch-metric-learning MPerClassSampler | PerBatch repeats / top-ups; window residency |
| detection_lvis | detectron2 RepeatFactor + aspect grouping + ResizeShortestEdge / pad | RepeatFactor absolute; ResizeShortestEdge (per-batch canvas); instance masks (batch crop / flip, crop_points) |
| clip_wds | open_clip webdataset | text column + ops, compressed manifests |
| medical_monai | MONAI RandCropByPosNegLabeld | background image_threshold |
| flow_raft | RAFT FlowAugmentor | asymmetric jitter, Occlude |
| video_multiview | mmaction2 5 clips x 3 crops | Clips(per_row=, align=EVEN, views=ThreeViews) |
| image_cls_timm | timm RandAugment + RandomErasing + Mixup | RandomAffine, RandAugment (PIL-exact, Triton), erasing modes, Mixup |
| sd_kohya | kohya sd-scripts buckets / repeats / captions | Resize(fit=forebay.Fit.COVER); partial batches (budget flush) |
| faces_star | STAR on 300VW | HFlip pairs, normal affine, video points, pixel-index points |
| landmarks_rwsa | STAR / RwSa AlignmentDataset on WFLW | heatmaps (+ contour heatmaps), BoxBlur, RandomNoise, gamma ranges, Occlude boxes / fill, BGR, face regions (Rows(within=, crop=)); edge maps not done |
| asr_lhotse | Lhotse DynamicBucketingSampler | budget batching (variable B) |
| lerobot_pusht | LeRobot v3 delta_timestamps | AV1, videos in place, neighbour rows (RowOffsets), clips anchored in an episode (Clips(at=, clamp=)), several video columns (cameras) |
| s2v_talkverse | TalkVerse VideoDatasetWithContextDynamicReso | aspect buckets with per-video crop boxes, clip audio in sync with the frames, whole-row text embedding with the clip |
| t2v_wan | musubi-tuner Wan dataset (BucketSelector, load_video, head clips) | joint image + video batches per (frames, height, width) key (frame-count tiers, per-key batch sizes); cached latents whose shape varies with the key |
| av2_cbgs | mmdet3d CBGS | Balance(multi=forebay.Multi.SUM); sweep point clouds open |
| ava256 | AVA-256 SingleCaptureDataset (official) | AVIF decode (libdav1d + libavif YUV -> RGB), zip members in place |
| detection_yolo | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | Pipeline.mosaic (cross-sample composition, OpenCV HSV port); CopyPaste / MixUp open |
| mnist_from_loader | PyTorch MNIST example (torchvision IDX parsing) | `forebay.ingest.from_loader` for data no engine reads; the writer records image sizes |
| lm_nanogpt | nanoGPT `get_batch` (TinyStories, GPT-2) | int64 ids by default (`cross_entropy` refuses int32 targets); unaligned window offsets not done (by design) |
| lm_megatron | Megatron-Core `GPTDataset` | loss mask without mask files, 0 after the end-of-document id (`--eod-mask-loss`); shuffling documents before cutting samples open |
| sft_trl | TRL `SFTTrainer` (BFD packing, completion-only loss) | padding-free batches (one concatenated row) open |

## Throughput (bench.py per entry)
Every bench has the same five rows, each delivering the same batch to the GPU (zoo/_bench.py):
1. **upstream default**: the project's own loader (or the port `reference.py` holds) with its own choices of
   decoder, transforms, caching and collation;
2. **optimized torch**: the fastest loader for that batch we could write with torch and ordinary libraries, without
   forebay (`reference_optimized.py`);
3. **forebay default**: forebay on the data as-is, with its automatic settings;
4. **forebay tuned**: the same with the settings `forebay.tune` measures for the machine;
5. **forebay primed**: data prepared for the pipeline (`prime_for`), and tuned.

Rows 1 and 2 get the settings that depend on the machine from a sweep on it (`_bench.best_loader`: `num_workers`,
`prefetch_factor`; the project's own values are always among those tried). A row that does not apply to an entry is listed with the reason. `check.py` compares rows 2 and
3 with row 1. The project's commit, the lines that set its choices and every difference of our copy are in
`upstream.py`, which writes the "Upstream" section of each README; `python zoo/upstream.py --verify` compares the
links with GitHub.

In the table below, canonical is upstream default, as-is is forebay default, and the last column forebay primed.

Measured on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (a Modal container), one run of every entry
(`bench/modal/runbook.py --steps zoo`, run 20261202-155812); `python bench/modal/zoo_tables.py RUN_DIR [--write]`
regenerates these tables and the example pages' from a run's results. docs/performance/index.md has the method,
each entry's description and the bottleneck analysis. Each run measures its batches or 20 s, whichever comes
first, but at least 10 batches.

| entry | canonical | forebay as-is | primed + tuned |
|---|---|---|---|
| image_cls_timm (ImageNet-500, RandAugment + erasing + mixup) | 2,069/s (timm DataLoader (workers 12)) | 15,102/s (x7.3) | 29,179/s (x14.1) (forebay primed + tuned) |
| clip_wds (COCO wds, B 256) | 1,578/s (open_clip wds (workers 12)) | 7,419/s (x4.7) | 23,300/s (x14.8) (forebay primed + tuned) |
| metric_learning (ImageNet-500, 64 x 4, B 256) | 2,615/s (PML + ImageFolder (workers 12)) | 28,986/s (x11.1) | 33,014/s (x12.6) (forebay primed + tuned) |
| detection_lvis (RFS + aspect grouping, B 16) | 851/s (detectron2 mapper (workers 12)) | 7,532/s (x8.9) | 9,740/s (x11.4) (forebay primed + tuned) |
| sd_kohya (COCO + LVIS tags, 13 buckets, B 8) | 606/s (kohya dataset (workers 12)) | 5,635/s (x9.3) | 6,369/s (x10.5) (forebay primed + tuned) |
| landmarks_rwsa (WFLW faces, 256^2 + 98 heatmaps, B 32) | 988/s (RwSa AlignmentDataset, heatmaps + edge maps (workers 12)) | 19,107/s (x19.3) | 20,933/s (x21.2) (forebay tuned) |
| cinic10_lance (CINIC-10 Lance test split, B 64; machine under load) | 14,671/s (recipe (Lance take + PIL, workers 12)) | 59,696/s (x4.1) | 61,635/s (x4.2) (forebay primed + tuned) |
| flickr8k_clip (Flickr8k Lance, 128 x 128 + bert-base-cased, B 32; machine under load) | 1,216/s (recipe (Lance take + OpenCV, workers 12)) | 8,972/s (x7.4) | 10,402/s (x8.6) (forebay primed + tuned) |
| flow_raft (Sintel pairs + flow, B 6) | 108/s (RAFT FlowDataset (workers 12)) | 1,200/s (x11.1) | 1,612/s (x14.9) (forebay primed + tuned) |
| medical_monai (MSD spleen, 96^3 x 4 per volume, B 8) | 29/s (MONAI CacheDataset (workers 8)) | 2,163/s (x74.3) | 1,906/s (x65.5) (forebay + window plan) |
| video_multiview (K400 val, 5 clips x 3 crops, views/s) | 552/s (mmaction-style decord (workers 12)) | 290/s (x0.5) | 946/s (x1.7) (forebay ingested + pool + hybrid decode) |
| faces_star (300VW, 8 x 256^2 clips, B 8) | 195/s (STAR clip loader (workers 12)) | 411/s (x2.1) | 3,220/s (x16.5) (forebay on STAR's JPEG frames (image clips)) |
| lerobot_pusht (pusht, 2 x 96^2 frames + state + 16-step actions, B 64) | 828/s (LeRobot __getitem__ path, ported (workers 8)) | 20,482/s (x24.7) | 24,356/s (x29.4) (forebay tuned) |
| s2v_talkverse (145 x 720p-bucket frames + 16 kHz audio + text embedding + reference frame, B 1) | 0.60/s (TalkVerse dataset (3 workers)) | 7.33/s (x12.1) | 7.41/s (x12.3) (forebay primed (CPU)) |
| asr_lhotse (LibriSpeech 100 h, 16 kHz, 200 s budget batches) | 1,561/s (Lhotse DynamicBucketingSampler + collate_audio (workers 12)) | 5,722/s (x3.7) | 6,479/s (x4.2) (forebay tuned) |
| av2_cbgs (AV2 val, 7 ring cameras at 256 x 512, CBGS, B 4) | 70/s (mmdet3d path ported: CBGS + cv2 multi-view load (workers 12)) | 381/s (x5.5) |  |
| ava256 (8 cameras of one capture, B 16) | 20/s (official loader (workers 4)) | 698/s (x35.3) | 2,802/s (x141.6) (forebay primed + tuned) |
| detection_yolo (LVIS val2017, imgsz 640, Mosaic + perspective + HSV + flip, B 16) | 1,167/s (ultralytics YOLODataset (workers 12)) | 2,363/s (x2.0) | 6,266/s (x5.4) (forebay primed + tuned) |

Priming alone vs priming + tuning (same run):

| entry | as-is | primed | primed + tuned | tuning |
|---|---|---|---|---|
| image_cls_timm | 15,102/s | 29,454/s | 29,179/s | image.decode_chunk=1 (noise) |
| clip_wds | 7,419/s | 14,815/s | 23,300/s | loader.threads=8, loader.lookahead=2, text workers 4 (+57%) |
| flow_raft | 1,200/s | 1,633/s | 1,612/s | kept the defaults |

### Memory and time to the first batch

RAM: the container's anonymous and shared memory (/proc/meminfo AnonPages + Shmem; the sandbox hides per-process
PSS, which _bench uses where it can), as added over the moment the loader started; the page cache is excluded.
VRAM: the GPU's used memory, as added (the bench is its only user). First batch: warm median.

| entry | canonical: RAM / VRAM / first batch | forebay as-is | forebay, last row |
|---|---|---|---|
| image_cls_timm | +6.2 / +0.4 / 2.34 s | +0.6 / +1.1 / 0.40 s | +0.9 / +0.6 / 0.89 s |
| clip_wds | +10.1 / +0.3 / 3.09 s | +3.6 / +0.8 / 23.85 s | +1.0 / +1.5 / 1.83 s |
| metric_learning | +5.8 / +0.3 / 1.97 s | +1.6 / +0.7 / 1.51 s | +1.5 / +0.4 / 0.53 s |
| detection_lvis | +1.9 / +0.1 / 0.97 s | +1.0 / +0.8 / 0.38 s | +1.0 / +0.8 / 0.40 s |
| sd_kohya | +1.5 / +0.0 / 1.05 s | +1.2 / +0.2 / 0.34 s | +0.3 / +0.0 / 0.08 s |
| landmarks_rwsa | +3.9 / +0.2 / 1.24 s | +0.3 / +0.3 / 0.10 s | +0.0 / +0.0 / 0.08 s |
| cinic10_lance | +0.8 / +0.0 / 0.53 s | +0.0 / +0.0 / 0.06 s | +0.0 / +0.0 / 0.06 s |
| flickr8k_clip | +1.2 / +0.0 / 0.93 s | +0.1 / +0.1 / 0.06 s | +0.0 / +0.0 / 0.03 s |
| flow_raft | +2.1 / +0.1 / 1.29 s | +0.5 / +0.3 / 0.33 s | +0.5 / +0.3 / 0.50 s |
| medical_monai | +3.2 / +0.1 / 2.70 s | +1.9 / +0.8 / 0.70 s | +3.1 / +0.8 / 1.46 s |
| video_multiview | +4.8 / +0.0 / 2.14 s | +0.3 / +1.0 / 0.55 s | +0.3 / +1.7 / 0.45 s |
| faces_star | +2.5 / +0.1 / 1.23 s | +0.3 / +0.7 / 0.44 s | +0.4 / +0.0 / 0.13 s |
| lerobot_pusht | +1.2 / +0.0 / 1.15 s | +0.3 / +0.0 / 0.12 s | +0.0 / +0.0 / 0.07 s |
| s2v_talkverse | +22.8 / +2.9 / 6.86 s | +0.3 / +8.0 / 0.38 s | +0.2 / +5.0 / 0.57 s |
| asr_lhotse | +1.4 / +0.0 / 0.60 s | +0.2 / +0.1 / 0.06 s | +0.2 / +0.1 / 0.06 s |
| av2_cbgs | +1.2 / +0.0 / 1.33 s | +0.9 / +0.2 / 0.29 s | |
| ava256 | +8.8 / +0.6 / 16.97 s | +0.9 / +2.0 / 0.23 s | +0.9 / +2.9 / 0.22 s |
| detection_yolo | +2.4 / +0.0 / 0.92 s | +0.1 / +0.1 / 0.09 s | +0.4 / +0.2 / 0.09 s |

## Bottlenecks

docs/performance/index.md#bottlenecks has the A100 run's per-path profile (cores, SM, NVDEC, PCIe) and limits.

### PCIe and object storage (desktop: RTX 2060 SUPER, Ryzen 5 3600, 2026-11-27; not repeated on the A100)
- PCIe: the tensor engine (latents, page-cached) delivers 12.3 GB/s = 94% of pinned H2D (13.1) at
  4.5 cores; 89% of that CPU is the kernel's page cache -> pinned copy (~3.2 GB/s per core, this
  box's measured page-cache ceiling: 19.4 GB/s). Filling PCIe 4 (~25 GB/s) this way takes ~8 cores:
  on the A100 box check cores per GPU and DRAM bandwidth, or skip the copy (GPUDirect Storage).
- S3 (local rustfs + 20 ms netem; no TLS): every engine runs at the store's limit (raw boto3 GETs
  peak at ~300/s for 230 KB ranges, forebay's audio reads 322/s); forebay.tune finds +3 to +23%
  (tensors 102 -> 124/s: remote_window, part size, one IO thread), video is NVDEC-bound (114/s
  S3 = local). The lever is fewer, larger reads, as explain says: images global shuffle 2,387/s,
  shuffle=forebay.Runs(64) 7,828/s (local defaults 7.4-9.4k); prime in plan order (0.02-0.04 GETs per
  sample). Real S3 (TLS CPU per GB, per-prefix request limits) is still a check for the A100 box.
