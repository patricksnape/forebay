# Video test-time multi-view: mmaction2 / VideoMAE (Kinetics-400)

## What the canonical loader does
`reference.py` ports mmaction2. `SampleFrames(clip_len=16, frame_interval=4, num_clips=5, test_mode=True)` puts the clips at the centres of equal parts of the video. `Resize(-1, 224)` and `ThreeCrop(224)` then give 3 square crops: the first, the last and the centre along the long side. That makes 15 views per video, whose scores are averaged.

## The Forebay pipeline
```python
--8<-- "zoo/video_multiview/forebay_loader.py"
```

- `Plan(units=forebay.Clips(per_row=5, align=forebay.Align.EVEN, views=forebay.ThreeViews(224)))` places 5 clips per video at the centres of equal parts, each with 3 square views. Each clip is exactly (frames - 1) x stride + 1 frames long.
- A [`forebay.Plan`][forebay.Plan] without shuffling, and with a batch that is a multiple of 15, puts whole videos in each batch. `batch["row"]` and `batch["view"]` group the views.
- [`forebay.Video`][forebay.Video] crops each view to its box and resizes it on the GPU. The decode mode, [`forebay.VideoDecode`][forebay.options.VideoDecode], picks NVDEC, CPU or HYBRID.

## Checked against the canonical loader
`python zoo/video_multiview/check.py K400_LANCE` runs the check on 20 videos, 300 views.

| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

## Throughput
The workload is Kinetics-400 val with 5 clips x 3 crops, counted in views/s. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-40GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is Forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is Forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| mmaction-style decord (workers 12) | 552/s |  | 4.8 GB | 0.0 GB | 2.14 s |
| Forebay as-is (mp4 files) | 290/s | x0.5 | 0.3 GB | 1.0 GB | 0.55 s |
| Forebay as-is + decoded pool | 659/s | x1.2 | 0.3 GB | 0.7 GB | 0.49 s |
| Forebay ingested + decoded pool | 651/s | x1.2 | 0.3 GB | 0.6 GB | 0.43 s |
| Forebay ingested + pool + hybrid decode | 946/s | x1.7 | 0.3 GB | 1.7 GB | 0.45 s |

NVDEC is the limit: the default of one session per engine keeps the A100's five engines about 80% busy as-is. The decoded pool serves the three crops of a clip from one decode, and the hybrid path adds CPU decoders.

## Caveats
- When a clip runs past the end of a short video, mmaction loops to the start and Forebay repeats the last frame.
- Forebay crops first and then resizes on the GPU. mmaction resizes the whole frame with cv2 bilinear and then crops. The pixels agree up to interpolation.
- On the A100, Forebay beats decord once the decoded pool serves the three crops from one decode (659 against 552 views/s), and the hybrid path goes further (946). Without the pool it decodes each view's clip and trails (290).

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
