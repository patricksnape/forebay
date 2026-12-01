# Performance

The [loader zoo](../examples/index.md) measures how quickly each loader supplies the inputs for a
particular training workload. The table distinguishes three configurations where measurements are
available.

1. **Canonical** uses the upstream loader or the port identified in the recipe. For PyTorch
   DataLoader baselines, the table gives the measured worker count.
2. **As-is** reads the source data using the preparation and decoder listed for that workload.
3. **Primed or tuned** measures the effect of changing the stored layout, runtime settings or both.
   The table identifies workloads that only use tuning.

## Method

- Each recipe reports which outputs it checked against the reference loader and the tolerance used
  for pixel or audio differences. Throughput measures batch delivery. End-to-end training time
  also depends on the model.
- Rates are steady-state samples per second unless the row specifies another unit, such as views per
  second. The reported rates are medians of three runs after warm-up, alternating loaders between runs.
- Data is warm in the page cache where it fits. The harness reads it in first, and says so when it does not
  fit.
- The machine has an RTX 2060 SUPER (8 GB, one NVDEC, no hardware JPEG engine), a Ryzen 5 3600 (6 cores,
  12 threads), PCIe 3 x16 (about 12 GB/s pinned) and local NVMe.
- To reproduce one entry, run `python zoo/<entry>/bench.py ...`. Each bench script's header lists its
  arguments. `ZOO_PROFILE_ONLY=1` prints a `resources:` line per profile. Each run keeps its
  [`forebay.trace`][forebay.trace] and [`explain`][forebay.explain.Report] profiles.

## Throughput

| entry | canonical | forebay as-is | primed + tuned |
|---|---|---|---|
| [clip_wds](../examples/clip_wds.md) (COCO wds, B 256) | 889/s (open_clip wds, 8 workers) | 3,315/s (x3.7; CPU JPEG decode bound) | 11,392/s (x12.8; antialiased bicubic as open_clip, `forebay.Tokenizer`) |
| [metric_learning](../examples/metric_learning.md) (ImageNet-500, 64 x 4, B 256) | 1,567/s (PML + ImageFolder, 12 workers) | 12,635/s (x8.1) | 19,623/s (x12.5) |
| [image_cls_timm](../examples/image_cls_timm.md) (ImageNet-500, RandAugment + erasing + mixup) | 1,358/s (timm, 12 workers) | 11,228/s (x8.3) | 17,772/s (x13.1) |
| [flow_raft](../examples/flow_raft.md) (Sintel pairs + flow, B 6) | 58/s (RAFT FlowDataset, 12 workers) | 640/s (x11.1) | 1,110/s (x19.2) |
| [ava256](../examples/ava256.md) (8 cameras of one capture, B 16) | 16/s (official loader, 4 workers) | 299/s (x19; AVIF in zips) | 1,162/s (x73) |
| [medical_monai](../examples/medical_monai.md) (MSD spleen, 96^3 x 4 per volume, B 8) | 33/s (CacheDataset, 4 workers) | 1,227/s (x37; ingested volumes) | 1,174/s (window plan) |
| [faces_star](../examples/faces_star.md) (300VW, 8 x 256^2 clips, B 8) | 116/s (STAR clip loader on frame JPEGs, 12 workers) | 146/s NVDEC (x1.3); 334/s hybrid NVDEC + CPU (x2.9) | 1,674/s per-track cropped videos (x14); 1,256/s on STAR's own JPEG frames (x11) |
| [landmarks_rwsa](../examples/landmarks_rwsa.md) (WFLW faces, 256^2 + 98 heatmaps, B 32) | 309/s (RwSa AlignmentDataset, 12 workers; 330/s without edge maps) | 10,362/s (x34; 9,736/s with contour heatmaps) | 13,962/s tuned (x45; no prime: boxes in source pixels) |
| [video_multiview](../examples/video_multiview.md) (K400 val, 5 clips x 3 crops, views/s) | 298/s (decord, 12 workers) | 112/s; with a decoded pool 307/s | ingested + pool 337/s; + hybrid 788/s (x2.6) |
| [detection_yolo](../examples/detection_yolo.md) (LVIS val2017, imgsz 640, Mosaic + perspective + HSV + flip, B 16) | 416/s (ultralytics YOLODataset, 4 workers) | 2,890/s (x6.9; CPU JPEG decode bound) | 4,179/s (x10.1; FBZC at 640, GPU decode) |
| [asr_lhotse](../examples/asr_lhotse.md) (LibriSpeech 100 h, 16 kHz, 200 s budget batches) | 1,030/s (Lhotse DynamicBucketingSampler + collate_audio, 12 workers) | 2,477/s (x2.4; FLAC decode) | 2,613/s tuned (x2.5; data 13 GB, larger than the page cache) |
| [s2v_talkverse](../examples/s2v_talkverse.md) (145 x 720p-bucket frames + 16 kHz audio + text embedding + reference frame, B 1) | 0.46/s (TalkVerse dataset, 3 workers) | 5.36/s (x11.5; CPU decode; NVDEC 1 session 3.04/s) | 5.47/s primed (x11.8; source size, measured GOP) |
| [lerobot_pusht](../examples/lerobot_pusht.md) (pusht, 2 x 96^2 frames + state + 16-step actions, B 64) | 950/s (LeRobot `__getitem__` path ported: PyAV seek + decode per sample, 8 workers) | 29,092/s (x30.6; AV1 in place, CPU decode) | 29,021/s tuned (`tune` keeps the defaults) |
| [av2_cbgs](../examples/av2_cbgs.md) (AV2 val, 7 ring cameras at 256 x 512, CBGS, B 4) | 38/s (mmdet3d path ported: CBGS + cv2 multi-view load, 12 workers) | 241/s (x6.4; 7 image lanes, 2 decode threads each) | not measured |
| [sd_kohya](../examples/sd_kohya.md) (COCO + LVIS tags, 13 buckets, B 8) | 346/s (kohya dataset, 8 workers) | 2,582/s (x7.5) | 5,334/s (x15.4; JPEG at 736) |
| [detection_lvis](../examples/detection_lvis.md) (RFS + aspect grouping, B 16) | 331/s (detectron2 mapper, 12 workers) | 2,791/s (x8.4) | 3,862/s (x11.7; JPEG at 800 / 1333) |

ava256's canonical rate comes from a run of the official loader at 4 workers. At that setting the loader
adds 8.6 GB of RAM, and together with the warmed capture it can exceed a bench memory cap. Upstream, each
camera lacks 0-7 of its 5,022 frames, and that loader reports them as failed members.

## Memory and time to the first batch

RAM is the peak PSS over the loader's process tree. DataLoader workers and their shared memory are
counted once, and pinned host memory is included. The page cache, which holds the dataset, is excluded.
The figure is what the loader added over the moment it started, since the interpreter, the libraries and
the CUDA context are there for every loader. VRAM is the peak NVML per-process GPU memory over the same
tree, also as added. First batch is the time in seconds from building the loader to its first batch, warm,
as a median. The bench reports the first run in a process, which includes worker start-up and kernel
compiles, as "cold".

| entry | canonical: RAM / VRAM / first batch | forebay as-is | forebay primed + tuned |
|---|---|---|---|
| clip_wds | +4.8 GB / +0.3 GB / 2.4 s | +1.2 / +0.8 / 0.45 s (13.7 s cold: open_clip's tokenizer processes start) | +0.7 / +1.3 / 0.42 s (`forebay.Tokenizer`) |
| metric_learning | +2.1 / +0.3 / 2.4 s | +1.6 / +0.7 / 1.2 s | +1.4 / +0.4 / 0.95 s |
| image_cls_timm | +2.1 / +0.4 / 2.8 s | +0.6 / +1.1 / 0.41 s | +0.3 / +0.4 / 0.26 s |
| flow_raft | +1.4 / +0.1 / 1.7 s | +0.5 / +0.3 / 0.31 s | +0.5 / +0.3 / 0.28 s |
| ava256 | +8.6 / +0.8 / 19.7 s | +2.0 / +2.4 / 1.4 s | +2.0 / +2.0 / 1.4 s |
| medical_monai | +2.6 / +0.1 / 14.3 s | +1.5 / +0.6 / 0.74 s | +2.7 / +0.6 / 0.93 s (window plan) |
| faces_star | +1.9 / +0.1 / 1.4 s | +0.4 / +0.6 / 0.29 s (hybrid) | +0.3 / +0.5 / 0.12 s (cropped videos); +0.2 / +0.2 / 0.12 s (JPEG frames) |
| landmarks_rwsa | +2.3 / +0.2 / 2.25 s | +0.3 / +0.3 / 0.11 s | +0.3 / +0.0 / 0.11 s |
| video_multiview | +2.0 / +0.0 / 2.0 s | +0.3 / +0.6 / 0.5 s | +0.3 / +1.2 / 0.24 s (hybrid) |
| detection_yolo | +0.8 / +0.0 / 0.40 s | +0.1 / +0.1 / 0.10 s | +0.4 / +0.2 / 0.11 s |
| asr_lhotse | +0.4 / +0.0 / 0.38 s | +0.2 / +0.0 / 0.07 s | +0.2 / +0.0 / 0.07 s |
| lerobot_pusht | +0.4 / +0.0 / 0.77 s | +0.0 / +0.0 / 0.05 s | +0.0 / +0.0 / 0.05 s |
| s2v_talkverse | +13.5 / +2.8 / 7.44 s | +0.1 / +2.3 / 0.70 s (CPU decode; NVDEC +7.0 VRAM) | +0.1 / +2.4 / 0.68 s |
| av2_cbgs | +0.8 / +0.0 / 1.63 s | +0.9 / +0.2 / 0.61 s | not measured |
| sd_kohya | +1.0 / +0.0 / 0.60 s | +1.2 / +0.2 / 0.28 s (bucket plan: a 256 MiB window, 4 pools resident) | +0.3 / +0.1 / 0.13 s |
| detection_lvis | +0.8 / +0.1 / 0.97 s | +1.0 / +0.3 / 0.45 s (window plan: 4 x 128 MiB pools) | +1.0 / +0.3 / 0.43 s |

Where the canonical loader's workers carry heavy state, forebay adds less RAM: 6x less for CLIP, 4x for
AVA, 4x for image_cls, 3x for RAFT and 7-20x for faces and multiview. For the light loaders (metric, LVIS
and kohya) it adds about the same. forebay's staging starts at the batch's output size and grows to the
high-water need, and the local read arena is sized to the batches in flight.

forebay uses more VRAM, +0.2 to +2.4 GB, for decode buffers, output pools and a prefetched batch. Warm, it
reaches its first batch sooner on every entry. As-is VRAM for image_cls varies between +0.7 and +1.1 GB from
run to run. kohya's bucket-plan window takes +1.2 GB of RAM as-is.

## Bottlenecks

This table shows what limits each path, and what to check on another machine. For each path it gives the
CPU cores used (process-tree CPU time over wall time), the GPU SM busy share and host-to-GPU PCIe rate from
NVML, and the per-thread busy share from the [`forebay.trace`][forebay.trace] JSON. A thread kind near 100%
is the binding limit. A busy `exec.retire` thread means the executor's GPU work is outstanding.
"Threads-bound" means the as-is default of 6 decode threads is busy while cores are left. "CPU-bound"
means the cores are saturated.

| entry / path | limit | evidence | levers |
|---|---|---|---|
| clip_wds as-is | decode threads (CPU JPEG) | 6.9 of 12 cores, 6 threads 100%, GPU 22% | threads (tuned), prime |
| clip_wds primed | GPU + PCIe, then the map thread | SM 80%, H2D 7.9 GB/s, executor work outstanding 97%; map thread 96% (Rust tokenizer 15 ms + augment 6 ms per batch of 256) | a faster GPU / PCIe 4; then `Tokenizer(threads=2)` |
| metric_learning as-is / primed | threads / CPU-bound (JPEG) | 6.6 / 11.5 of 12 cores, GPU 23 / 31% | nvJPEG on a hardware JPEG engine (A100, H100), more cores |
| image_cls_timm as-is / primed | threads / CPU-bound (JPEG) | 7.5 / 11.3 cores, GPU 35 / 60% | as metric_learning |
| sd_kohya as-is / primed | threads / CPU-bound (JPEG) | 6.8 / 10.9 cores, GPU 28 / 42% | as metric_learning |
| landmarks_rwsa as-is / tuned | threads / CPU-bound (JPEG) | 7.4 / 11.0 cores, GPU 60% | as metric_learning |
| detection_lvis as-is / primed | CPU-bound at the physical cores (JPEG at 800 x 1333) | 6 threads 92-94%, 6.7 cores; 9 or 12 threads no faster (SMT adds nothing at this size), `tune` keeps 6 | as metric_learning |
| av2_cbgs | CPU-bound (7 large camera JPEGs per sample, 7.4 ms each) | 11.0 of 12 cores, GPU 9% | as metric_learning; prime at the training size |
| ava256 as-is / primed | CPU-bound (AVIF / JPEG decode) | 10.7 / 10.2 cores, 12 threads 87-97% | more cores; primed JPEG goes to the nvJPEG engine |
| asr_lhotse | CPU-bound (FLAC decode) | 6.3 cores at 6 threads, 11.4 tuned, GPU 17% | more cores; PCM storage decodes about 10x cheaper at about 2x the bytes |
| flow_raft as-is | CPU PNG decode | 12 threads 100% | FBZC (`explain` suggests it): the primed path |
| flow_raft primed | GPU (augment, warp kernels) + PCIe | SM 71%, executor work outstanding 74%, H2D 7.6 GB/s; decoders 14%, consumer 30% | a faster GPU / PCIe 4 |
| detection_yolo as-is | threads (CPU JPEG) | 7.2 cores, 6 threads 100% | threads, prime |
| detection_yolo primed | GPU (mosaic + resize), then the consumer thread | SM 75%, executor work outstanding 99%; consumer thread 78%; decoders 35% | a faster GPU; then the mosaic stage's host work |
| medical_monai plain | GPU (nvCOMP decompress + patch gather) | SM 69%; the IO loop waits 67% of the time for a staging region (they return when their GPU work retires); patch workers 24% busy, reads 9 ms per step with 4 in flight; 42.8 chunks per patch | a faster GPU; larger chunks (fewer, bigger decompress frames) |
| medical_monai window plan | window reads (a volume read whole per window) | each step waits 26 ms for its window (several in flight); staging never waits; SM 61% | larger / earlier window prefetch; plain per-patch reads are faster on page-cached volumes |
| faces_star NVDEC | the NVDEC engine | 3 sessions 100%; 3, 5 or 8 sessions all 145/s (NVML's decoder % reads about 30% at saturation here: not a saturation signal) | more engines (A100: 5 NVDEC; raise sessions); hybrid |
| faces_star hybrid / cropped videos | NVDEC + CPU decoders both saturated | 3 sessions and 6 CPU workers about 100% | as above; more cores |
| video_multiview | the NVDEC engine (+ CPU in hybrid) | 3 sessions 100%, 0.4 cores; hybrid 6.6 cores | as faces_star |
| lerobot_pusht | CPU-bound (AV1 decode, libdav1d; Turing NVDEC has no AV1) | 8.1 of 12 cores, GPU 21-25% | NVDEC AV1 (Ampere or newer, e.g. A100), more cores |

On a machine with a hardware JPEG engine and a larger GPU, the CPU-bound group has the most to gain. This
group is metric_learning, image_cls_timm, sd_kohya, landmarks_rwsa, detection_lvis, av2_cbgs, ava256, and
clip_wds and detection_yolo as-is. Its levers are batched nvJPEG on the engine and the core count per GPU.
Per-image nvJPEG is slower than the CPU on this machine. The GPU and PCIe group (clip_wds, flow_raft and
detection_yolo primed, and medical_monai) moves to its next limit, which the table names. The video group
needs its session count raised to the engine count.

## PCIe and object storage
- **PCIe.** The tensor lane, reading page-cached latents, delivers 12.3 GB/s at 4.5 cores. That is 94% of
  the pinned host-to-device bandwidth of 13.1 GB/s. 89% of that CPU time is the kernel's copy from the page
  cache to pinned memory, at about 3.2 GB/s per core. This machine's measured page-cache ceiling is
  19.4 GB/s. Filling PCIe 4 (about 25 GB/s) this way takes about 8 cores. On a larger machine, check the
  cores per GPU and the DRAM bandwidth, or skip the copy with GPUDirect Storage.
- **S3.** These runs use a local object store with 20 ms of added latency and no TLS. Every lane runs at
  the store's limit: raw boto3 GETs peak at about 300/s for 230 KB ranges, and forebay's audio reads reach
  322/s. [`tune`][forebay.tune] finds +3 to +23%. For tensors it raises the rate from 102 to 124/s by
  setting `remote_window`, the part size and one IO thread. Video is NVDEC-bound, at 114/s on S3, the same
  as local. As `explain` says, the lever is fewer, larger reads. Images with a global shuffle run at
  2,387/s, and with `shuffle=forebay.Runs(64)` at 7,828/s, against local defaults of 7.4-9.4k/s. Priming in
  plan order brings the cost to 0.02-0.04 GETs per sample. Real S3, with its TLS CPU cost per GB and
  per-prefix request limits, has not been measured.
