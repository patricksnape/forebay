# Video test-time multi-view: mmaction2 / VideoMAE (Kinetics-400)

## What the canonical loader does
mmaction2 (ported in `reference.py`): `SampleFrames(clip_len=16, frame_interval=4, num_clips=5, test_mode=True)` puts clips at the centres of equal parts of the video; `Resize(-1, 224)` + `ThreeCrop(224)` gives 3 square crops (first, last and centre along the long side). That is 15 views per video, whose scores are averaged.

## The forebay pipeline
```python
--8<-- "zoo/video_multiview/forebay_loader.py"
```

- [`forebay.UnitTable.multiview`][forebay.UnitTable] builds clips x crops units per video, each exactly one clip long ((frames - 1) x stride + 1 frames) with its crop box.
- [`forebay.Plan`][forebay.Plan] with `shuffle=forebay.Shuffle.NONE` and a batch that is a multiple of 15 puts whole videos in each batch; `batch["row"]` and `batch["view"]` group the views.
- [`Pipeline.video`][forebay.Pipeline.video] with `crop=forebay.VideoCrop.UNITS` crops each view by its unit's box and resizes on the GPU; `decode` picks [`forebay.VideoDecode`][forebay.options.VideoDecode] NVDEC, CPU or HYBRID.

## Checked against the canonical loader
`python zoo/video_multiview/check.py K400_LANCE` (20 videos, 300 views).

| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

## Throughput
Kinetics-400 val, 5 clips x 3 crops (views/s). Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (decord, 12 workers) | as-is | ingested + tuned |
|---|---|---|
| 298/s | 112/s (NVDEC); 307/s with a decoded pool | 337/s with a pool; 788/s hybrid NVDEC + CPU (x2.6) |

The NVDEC engine is the limit (one engine, three sessions); the hybrid path adds CPU decoders.

## Caveats
- A clip running past a short video's end: mmaction loops to the start, forebay repeats the last frame.
- forebay crops, then resizes on the GPU; mmaction resizes the whole frame (cv2 bilinear), then crops. Pixels agree up to interpolation.
- Throughput needs the hybrid path or a decoded pool to beat decord on this machine (one NVDEC engine).
