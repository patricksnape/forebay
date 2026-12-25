# Performance

The [loader zoo](../examples/index.md) measures how quickly each loader supplies the inputs for a
particular training workload. The table distinguishes three configurations where measurements are
available.

1. **Original** uses the upstream loader or the port identified in the recipe. For PyTorch
   DataLoader baselines, the table gives the measured worker count.
2. **As-is** reads the source data using the preparation and decoder listed for that workload.
3. **Optimised** changes the stored layout, the runtime settings or the pipeline. The cell names which,
   because it is not the same change for every workload.

Every ratio compares Forebay with the loader the project ships, at the worker count the table gives.
None of them compares it with the fastest loader you could write in PyTorch.

The ratios for lerobot_pusht, av2_cbgs and detection_lvis are too high. Their original-loader rates come
from ports that are slower than the ones in the zoo now. On a desktop, the zoo's ports run 3.3, 1.8 and 1.3
times as fast as the ones measured here.

For a comparison with the model running, see [Comparing Forebay with a PyTorch DataLoader](pytorch.md).
It follows two workloads from the first batch through training and a mid-epoch restart.
[Comparing Forebay with other data loaders](loaders.md) runs DALI, FFCV, WebDataset, Mosaic Streaming, SPDL and
PyTorch on the same images.

## Method

- Each recipe reports which outputs it checked against the reference loader and the tolerance used
  for pixel or audio differences. Throughput measures batch delivery. End-to-end training time
  also depends on the model.
- Rates are steady-state samples per second unless the row specifies another unit, such as views per
  second. The reported rates are medians of three runs after warm-up, alternating loaders between runs.
- Data is warm in the page cache where it fits. The harness reads it in first, and says so when it does not
  fit. Steady numbers need that warm-up to finish before timing starts. Comparing loaders on different datasets
  (Forebay against FFCV's format, say) that together exceed the RAM, warm each dataset right before its loader
  and run that loader's repeats back to back. Alternating between them left the kernel reclaiming pages during
  the next run: on the desktop, Forebay's rate then varied from 8k to 18k images/s, against 17.3k to 17.9k back
  to back.
- The machine is a Modal container with an A100-SXM4-80GB (5 NVDEC engines, a hardware JPEG engine, PCIe 4),
  16 CPU cores and 64 GiB of RAM. The data is copied to the container's local disk first. Every entry ran once,
  in one container, with `bench/modal/runbook.py` (`--steps zoo`); `bench/modal/zoo_tables.py` writes these
  tables from its results. detection_lvis, video_multiview, faces_star and s2v_talkverse were re-run after
  fixes on an A100-SXM4-40GB, the same chip with half the HBM.
- Each run measures its batches or 20 seconds, whichever comes first, but at least 10 batches, after a warm-up
  of its batches or 10 seconds.
- The multi-GPU figures in [Choosing settings](../concepts/performance.md#measured-on-4-a100s) come from
  [`bench/train/multigpu.py`](https://github.com/patricksnape/forebay/blob/main/bench/train/multigpu.py). It runs N data-parallel ranks as processes or from one process, as
  simulated machines with their own share of the cores, pinned or not, with or without a training step and DDP,
  and reports images/s, the wait per step and the machine's RAM.
- To reproduce one entry, run `python zoo/<entry>/bench.py ...`. Each bench script's header lists its
  arguments. `ZOO_PROFILE_ONLY=1` prints a `resources:` line per profile. Each run keeps its
  [`forebay.trace`][forebay.trace] and [`explain`][forebay.explain.Report] profiles.

## Throughput

| entry | original | Forebay as-is | Forebay optimised |
|---|---|---|---|
| [image_cls_timm](../examples/image_cls_timm.md) (ImageNet-500, RandAugment + erasing + mixup) | 2,069/s (timm DataLoader (workers 12)) | 15,102/s (x7.3) | 29,179/s (x14.1) (Forebay primed + tuned) |
| [clip_wds](../examples/clip_wds.md) (COCO wds, B 256) | 1,578/s (open_clip wds (workers 12)) | 7,419/s (x4.7) | 23,300/s (x14.8) (Forebay primed + tuned) |
| [metric_learning](../examples/metric_learning.md) (ImageNet-500, 64 x 4, B 256) | 2,615/s (PML + ImageFolder (workers 12)) | 28,986/s (x11.1) | 33,014/s (x12.6) (Forebay primed + tuned) |
| [detection_lvis](../examples/detection_lvis.md) (RFS + aspect grouping, B 16) | 851/s (detectron2 mapper (workers 12)) | 7,532/s (x8.9) | 9,740/s (x11.4) (Forebay primed + tuned) |
| [sd_kohya](../examples/sd_kohya.md) (COCO + LVIS tags, 13 buckets, B 8) | 606/s (kohya dataset (workers 12)) | 5,635/s (x9.3) | 6,369/s (x10.5) (Forebay primed + tuned) |
| [landmarks_rwsa](../examples/landmarks_rwsa.md) (WFLW faces, 256^2 + 98 heatmaps, B 32) | 988/s (RwSa AlignmentDataset, heatmaps + edge maps (workers 12)) | 19,107/s (x19.3) | 20,933/s (x21.2) (Forebay tuned) |
| [cinic10_lance](../examples/cinic10_lance.md) (CINIC-10 test, Lance in place, B 64) | 14,671/s (recipe (Lance take + PIL, workers 12)) | 59,696/s (x4.1) | 61,635/s (x4.2) (Forebay primed + tuned) |
| [flickr8k_clip](../examples/flickr8k_clip.md) (Flickr8k images + captions, Lance, B 32) | 1,216/s (recipe (Lance take + OpenCV, workers 12)) | 8,972/s (x7.4) | 10,402/s (x8.6) (Forebay primed + tuned) |
| [flow_raft](../examples/flow_raft.md) (Sintel pairs + flow, B 6) | 108/s (RAFT FlowDataset (workers 12)) | 1,200/s (x11.1) | 1,612/s (x14.9) (Forebay primed + tuned) |
| [medical_monai](../examples/medical_monai.md) (MSD spleen, 96^3 x 4 per volume, B 8) | 29/s (MONAI CacheDataset (workers 8)) | 2,163/s (x74.3) | 1,906/s (x65.5) (Forebay + window plan) |
| [video_multiview](../examples/video_multiview.md) (K400 val, 5 clips x 3 crops, views/s) | 552/s (mmaction-style decord (workers 12)) | 290/s (x0.5) | 946/s (x1.7) (Forebay ingested + pool + hybrid decode) |
| [faces_star](../examples/faces_star.md) (300VW, 8 x 256^2 clips, B 8) | 195/s (STAR clip loader (workers 12)) | 411/s (x2.1) | 3,220/s (x16.5) (Forebay on STAR's JPEG frames (image clips)) |
| [lerobot_pusht](../examples/lerobot_pusht.md) (pusht, 2 x 96^2 frames + state + 16-step actions, B 64) | 828/s (LeRobot __getitem__ path, ported (workers 8)) | 20,482/s (x24.7) | 24,356/s (x29.4) (Forebay tuned) |
| [s2v_talkverse](../examples/s2v_talkverse.md) (145 x 720p-bucket frames + 16 kHz audio + text embedding + reference frame, B 1) | 0.60/s (TalkVerse dataset (3 workers)) | 7.33/s (x12.1) | 7.41/s (x12.3) (Forebay primed (CPU)) |
| [asr_lhotse](../examples/asr_lhotse.md) (LibriSpeech 100 h, 16 kHz, 200 s budget batches) | 1,561/s (Lhotse DynamicBucketingSampler + collate_audio (workers 12)) | 5,722/s (x3.7) | 6,479/s (x4.2) (Forebay tuned) |
| [av2_cbgs](../examples/av2_cbgs.md) (AV2 val, 7 ring cameras at 256 x 512, CBGS, B 4) | 70/s (mmdet3d path ported: CBGS + cv2 multi-view load (workers 12)) | 381/s (x5.5) |  |
| [ava256](../examples/ava256.md) (8 cameras of one capture, B 16) | 20/s (official loader (workers 4)) | 698/s (x35.3) | 2,802/s (x141.6) (Forebay primed + tuned) |
| [detection_yolo](../examples/detection_yolo.md) (LVIS val2017, imgsz 640, Mosaic + perspective + HSV + flip, B 16) | 1,167/s (ultralytics YOLODataset (workers 12)) | 2,363/s (x2.0) | 6,266/s (x5.4) (Forebay primed + tuned) |

ava256's official loader reads the 40,110 (frame, camera) samples whose files exist, as Forebay's index does:
the published capture lists 5 frames with no mesh, texture or head pose, and 31 camera images its zips do not
hold. At 4 workers the official loader adds 8.8 GB of RAM.

## Memory and time to the first batch

RAM is the peak of the container's anonymous and shared memory (`AnonPages` + `Shmem` in its
`/proc/meminfo`): the container holds only the bench, each page counts once, DataLoader workers' shared memory
included, and the page cache, which holds the dataset, is excluded. The sandbox hides the per-process figures
(`zoo/_bench.py` uses the PSS of the loader's process tree where it can). The figure is what the loader added
over the moment it started, since the interpreter, the libraries and the CUDA context are there for every
loader. VRAM is the peak of the GPU's used memory, also as added; the bench is the GPU's only user. First batch is the time in seconds from building the loader to its first batch, warm,
as a median. The bench reports the first run in a process, which includes worker start-up and kernel
compiles, as "cold".

| entry | original: RAM / VRAM / first batch | Forebay as-is | Forebay, the last row of the throughput table |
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

Where the original loader's workers carry heavy state, Forebay adds less RAM: about 10x less for CLIP and AVA,
7x for image_cls, 4x for RAFT and metric learning, 6x for faces and 16x for multiview. TalkVerse's workers add
22.8 GB, Forebay 0.3 GB.

Forebay uses more VRAM, up to +2.9 GB for decode buffers, output pools and a prefetched batch, and +8.0 GB for
TalkVerse's 145-frame 720p clips decoded by NVDEC (+4.9 GB on the CPU path). Warm, it reaches its first batch
sooner than the original loader on every entry except clip_wds as-is, whose 23.9 s is its tokenizer processes
starting.

## Bottlenecks

This table shows what limits each path on the A100 machine, and what to check on another. For each profiled path
it gives the samples/s while traced, the CPU cores used (process-tree CPU time over wall time), and from NVML the
GPU's SM busy share, the NVDEC busy share and the host-to-GPU PCIe rate. The limit is read from those figures. The
sandbox's CPU accounting is approximate: clip_wds as-is shows 21 cores in a 16-core container.

| entry / path | samples/s | cores of 16 | SM | NVDEC | H2D GB/s | limit |
|---|---|---|---|---|---|---|
| image_cls_timm as-is / primed | 15,861 / 25,489 | 8.9 / 15.2 | 37 / 65% | | 3.6 / 4.6 | decode threads / the cores (CPU JPEG) |
| clip_wds as-is / primed | 7,440 / 21,819 | 21.1 / 5.5 | 34 / 95% | | 3.5 / 6.0 | CPU JPEG at full size / the GPU (augment, normalise) |
| metric_learning as-is / primed | 26,617 / 30,039 | 15.4 / 15.3 | 51 / 48% | | 5.7 / 5.4 | the cores (CPU JPEG) |
| detection_lvis as-is / primed | 6,335 / 8,581 | 15.8 / 15.4 | 56 / 75% | | 5.7 / 8.0 | the cores (CPU JPEG decode at full size) |
| detection_yolo as-is / primed | 2,351 / 7,221 | 5.6 / 4.5 | 18 / 90% | | 2.2 / 3.6 | neither the cores nor the GPU as-is / the GPU (mosaic, resize) |
| sd_kohya as-is / primed | 4,961 / 5,677 | 11.7 / 10.6 | 56 / 74% | | 4.2 / 5.0 | CPU JPEG, then the GPU |
| landmarks_rwsa as-is / tuned | 21,019 / 21,525 | 13.4 / 14.1 | 47% | | 2.2 | the cores (CPU JPEG) |
| cinic10_lance as-is / primed | 57,809 / 59,873 | 7.2 / 5.8 | 5 / 44% | | 0.2 | per-batch host work at B 64 (the loop waits 89%) |
| flickr8k_clip as-is / primed | 8,229 / 10,681 | 15.7 / 3.0 | 5 / 7% | | 0.5 / 0.6 | the cores (full-size JPEG) / the consumer's text stage |
| flow_raft as-is / primed | 968 / 1,439 | 13.6 / 8.7 | 75 / 91% | | 7.9 / 8.9 | CPU PNG, then the GPU (augment, warp) / the GPU |
| medical_monai plain / window | 2,224 / 1,791 | 5.4 / 7.5 | 94 / 93% | | 3.5 / 2.8 | the GPU (nvCOMP decompress, box gather) |
| video_multiview as-is / pool / hybrid | 288 / 735 / 1,161 | 1.7 / 1.8 / 9.8 | 28 / 48 / 48% | 81 / 72 / 54% | 0.3 / 0.3 / 1.1 | NVDEC sessions, then the CPU decoders in hybrid |
| faces_star NVDEC / hybrid / cropped / frames | 423 / 682 / 2,743 / 2,660 | 1.3 / 9.2 / 10.5 / 14.7 | 14 / 38 / 42 / 62% | 84 / 81 / 72 / 0% | 0.3 / 3.2 / 1.9 / 7.1 | NVDEC sessions; CPU JPEG for the frames |
| lerobot_pusht / tuned | 20,268 / 25,014 | 7.0 / 8.8 | 30 / 34% | | 0.6 / 0.8 | AV1 decode on the CPU (the bench decodes on the CPU, not NVDEC) |
| asr_lhotse / tuned | 5,365 / 5,767 | 15.0 / 15.1 | 40 / 36% | | 4.6 / 5.3 | the cores (FLAC decode) |
| av2_cbgs | 363 | 13.3 | 14% | | 2.4 | the cores (7 large camera JPEGs per sample) |
| ava256 as-is / primed | 696 / 2,449 | 14.0 / 11.4 | 24 / 94% | | 4.1 / 14.0 | the cores (AVIF) / the GPU and PCIe |

The A100's NVDEC figure is the engines' average: the video paths stop at about half, so their sessions (3 by
default), not the five engines, set the pace, and `forebay.tuning.Video(sessions=)` is the lever. The CPU-bound
group (image_cls, metric_learning, landmarks_rwsa, asr_lhotse, av2_cbgs, ava256 as-is) gains from more cores per
GPU or, for JPEG, from the hardware engine (`jpeg=forebay.Jpeg.HARDWARE`), which these runs did not use. The
primed image paths of clip_wds, flow_raft, medical_monai and ava256 reach the GPU itself.

## PCIe and object storage

These were measured on a desktop (an RTX 2060 SUPER, a Ryzen 5 3600 with 12 threads, PCIe 3) and have not been
repeated on the A100 machine.

- **PCIe.** `forebay.Tensor`, reading page-cached latents, delivers 12.3 GB/s at 4.5 cores. That is 94% of
  the pinned host-to-device bandwidth of 13.1 GB/s. 89% of that CPU time is the kernel's copy from the page
  cache to pinned memory, at about 3.2 GB/s per core. This machine's measured page-cache ceiling is
  19.4 GB/s. Filling PCIe 4 (about 25 GB/s) this way takes about 8 cores. On a larger machine, check the
  cores per GPU and the DRAM bandwidth, or skip the copy with GPUDirect Storage.
- **S3.** These runs use a local object store with 20 ms of added latency and no TLS. Every source runs at
  the store's limit: raw boto3 GETs peak at about 300/s for 230 KB ranges, and Forebay's audio reads reach
  322/s. [`tune`][forebay.tune] finds +3 to +23%. For tensors it raises the rate from 102 to 124/s by
  setting `remote_window`, the part size and one IO thread. Video is NVDEC-bound, at 114/s on S3, the same
  as local. As `explain` says, the lever is fewer, larger reads. Images with a global shuffle run at
  2,387/s, and with `shuffle=forebay.Runs(64)` at 7,828/s, against local defaults of 7.4-9.4k/s. Priming in
  plan order brings the cost to 0.02-0.04 GETs per sample. [Choosing settings](../concepts/performance.md#object-store-s3)
  compares every read shape with a training step. Real S3, with its TLS CPU cost per GB and
  per-prefix request limits, has not been measured.
