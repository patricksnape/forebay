# Video test-time multi-view: mmaction2 / VideoMAE (K400)

## Original loader

mmaction2, ported in `reference.py`. SampleFrames(clip_len 16, frame_interval 4,
num_clips 5, test_mode) puts clips at the centres of equal parts of the frames; Resize(-1, 224) +
ThreeCrop(224) gives 3 square crops (first, last, centre along the long side); 15 views per video,
scores averaged.

## Forebay pipeline

`forebay.Clips(frames=16, stride=4, per_row=5, align=forebay.Align.EVEN, views=forebay.ThreeViews(224))`
makes the views the plan's samples (each clip at the centre of its part, with its crop box), counted from the
manifest. `Plan(shuffle=forebay.Shuffle.NONE, global_batch_size=k * 15, units=...)` +
`forebay.Pipeline(plan, forebay.Video()).transform(forebay.Resize((224, 224)))` then puts whole videos in each
batch, grouped by `batch["row"]`; `batch["view"]` is `clip * 3 + crop`.

## Check

`python zoo/video_multiview/check.py K400_INDEX`, the mp4s indexed in place; 20 videos, 300 views:

| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

## Throughput

`python zoo/video_multiview/bench.py MP4_DIR INDEX_DIR K400_LANCE` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- When a clip runs past the end of a short video, mmaction2 loops to the start. Forebay repeats the last frame
  (frame -1).
- Forebay crops, then resizes on the GPU; mmaction2 resizes the whole frame (cv2 bilinear), then crops. The pixels are
  equal up to interpolation.
- Each clip spans exactly ((frames - 1) * stride + 1) / fps, so the planner has no slack to draw a start in.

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
