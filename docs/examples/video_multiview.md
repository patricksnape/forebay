# Evaluate multiple views of a video { #video-test-time-multi-view-mmaction2-videomae-kinetics-400 }

To score a video classifier on Kinetics-400, you usually do not show it one clip. You take
several clips across the video, crop each in several places and average the scores. This
example makes the 5 clips x 3 crops of mmaction2 and VideoMAE, and shows how to avoid
decoding each clip three times.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` ports mmaction2.

1. `SampleFrames(clip_len=16, frame_interval=4, num_clips=5, test_mode=True)` splits the
   video into 5 equal parts and puts a clip at the centre of each.
2. `Resize(-1, 224)` sets the short side to 224.
3. `ThreeCrop(224)` takes 3 square crops along the long side, at the start, the centre and
   the end.

The model scores the 15 views of each video, and the average is the prediction.

## The Forebay pipeline

```python
--8<-- "zoo/video_multiview/forebay_loader.py"
```

[`forebay.Clips`][forebay.Clips] describes the views. `per_row=5` with
`at=forebay.Even()` puts 5 clips at the centres of equal parts, and
[`forebay.ThreeViews(224)`][forebay.ThreeViews] takes three square views of each. A clip
spans exactly (frames - 1) x stride + 1 frames of the video.

**How do you group the views again?** The [`forebay.Plan`][forebay.Plan] does not shuffle,
and its batch size is a multiple of 15. Every batch therefore holds whole videos.
`batch["row"]` says which video a view comes from, and `batch["view"]` which view it is.

[`forebay.Video`][forebay.Video] crops each view and resizes it on the GPU.
[`forebay.VideoDecode`][forebay.options.VideoDecode] chooses between NVDEC, the CPU and
both together.

The three crops of a clip show the same frames. `gpu_pool_mb` keeps decoded frames in GPU
memory, so Forebay decodes them once and crops them three times.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/video_multiview/check.py K400_INDEX` runs the check on 20 videos, or 300
views. `K400_INDEX` is a dataset of the MP4 files, made with `forebay.index.files`.

| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

A level is a difference of one in an 8-bit pixel value.

## Throughput

The workload is the Kinetics-400 validation set with 5 clips x 3 crops. Rates count views.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 594/s | 0.81× | 8.68 GiB | 0.00 GiB | 3.63 s |
    | Optimised PyTorch (16 workers) | 735/s | 1.00× | 4.10 GiB | 0.40 GiB | 1.55 s |
    | Forebay default | 1,293/s | 1.76× | 0.28 GiB | 0.91 GiB | 0.19 s |
    | Forebay tuned | 1,296/s | 1.76× | 0.01 GiB | 0.09 GiB | 0.14 s |
    | Forebay default, ingested | 1,218/s | — | 0.01 GiB | 0.06 GiB | 0.14 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (16 workers) | 208/s | 0.57× | 4.25 GiB | 0.00 GiB | 5.40 s |
    | Optimised PyTorch (12 workers) | 368/s | 1.00× | 2.18 GiB | 0.33 GiB | 1.93 s |
    | Forebay default | 846/s | 2.30× | 0.31 GiB | 2.11 GiB | 0.23 s |
    | Forebay tuned | 931/s | 2.53× | 0.28 GiB | 1.35 GiB | 0.26 s |
    | Forebay default, NVDEC only | 330/s | — | 0.28 GiB | 0.51 GiB | 0.32 s |
    | Forebay default, ingested | 830/s | — | 0.28 GiB | 1.47 GiB | 0.22 s |

<!-- /zoo:rates -->

The ingested variant reads a Forebay dataset written from the same MP4 files.

## Caveats

- **Short videos.** When a clip runs past the end of the video, mmaction2 continues from
  the start. Forebay repeats the last frame.
- **Crop, then resize.** mmaction2 resizes the whole frame with cv2's bilinear filter and
  then crops. Forebay crops first and resizes on the GPU. The pixels agree up to
  interpolation.

## Upstream
[open-mmlab/mmaction2](https://github.com/open-mmlab/mmaction2/tree/a5a167dff2399e2d182a60332325f9c0d4663517) at commit `a5a167dff2399e2d182a60332325f9c0d4663517` (commit of 2026-03-18, the current head; the last release, v1.2.0, is from 2023).

- The "upstream default" row runs a port of the test pipeline: mmaction2 needs mmcv's compiled build.
- Upstream's own machine settings: 8 workers, persistent, batches of 1 video. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| frame sampling | [`mmaction/datasets/transforms/loading.py`, line 275](https://github.com/open-mmlab/mmaction2/blob/a5a167dff2399e2d182a60332325f9c0d4663517/mmaction/datasets/transforms/loading.py#L275-L314) |
| decode | [`mmaction/datasets/transforms/loading.py`, line 1170](https://github.com/open-mmlab/mmaction2/blob/a5a167dff2399e2d182a60332325f9c0d4663517/mmaction/datasets/transforms/loading.py#L1170-L1250) |
| resize | [`mmaction/datasets/transforms/processing.py`, line 598](https://github.com/open-mmlab/mmaction2/blob/a5a167dff2399e2d182a60332325f9c0d4663517/mmaction/datasets/transforms/processing.py#L598-L727) |
| three crops | [`mmaction/datasets/transforms/processing.py`, line 1136](https://github.com/open-mmlab/mmaction2/blob/a5a167dff2399e2d182a60332325f9c0d4663517/mmaction/datasets/transforms/processing.py#L1136-L1205) |
| test pipeline and `DataLoader` settings | [`configs/recognition/videomae/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400.py`, line 33](https://github.com/open-mmlab/mmaction2/blob/a5a167dff2399e2d182a60332325f9c0d4663517/configs/recognition/videomae/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400.py#L33-L58) |

Where our loader differs from upstream's:

- one OpenCV thread and one decord thread for each worker, decord's default in mmaction2
- uint8 views: the normalisation is on the GPU upstream (`ActionDataPreprocessor`) and is left out of every row
