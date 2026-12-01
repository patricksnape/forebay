# Video test-time multi-view: mmaction2 / VideoMAE (Kinetics-400)

## What the canonical loader does
`reference.py` ports mmaction2. `SampleFrames(clip_len=16, frame_interval=4, num_clips=5, test_mode=True)` puts the clips at the centres of equal parts of the video. `Resize(-1, 224)` and `ThreeCrop(224)` then give 3 square crops: the first, the last and the centre along the long side. That makes 15 views per video, whose scores are averaged.

## The forebay pipeline
```python
--8<-- "zoo/video_multiview/forebay_loader.py"
```

- [`forebay.UnitTable.multiview`][forebay.UnitTable.multiview] builds clips x crops units per video. Each unit is exactly one clip long, (frames - 1) x stride + 1 frames, and carries its crop box.
- A [`forebay.Plan`][forebay.Plan] without shuffling, and with a batch that is a multiple of 15, puts whole videos in each batch. `batch["row"]` and `batch["view"]` group the views.
- [`Pipeline.video`][forebay.Pipeline.video] crops each view to its unit's box and resizes it on the GPU. The decode mode, [`forebay.VideoDecode`][forebay.options.VideoDecode], picks NVDEC, CPU or HYBRID.

## Checked against the canonical loader
`python zoo/video_multiview/check.py K400_LANCE` runs the check on 20 videos, 300 views.

| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

## Throughput
The workload is Kinetics-400 val with 5 clips x 3 crops, counted in views/s. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (decord, 12 workers) | as-is | ingested + tuned |
|---|---|---|
| 298/s | 112/s (NVDEC); 307/s with a decoded pool | 337/s with a pool; 788/s hybrid NVDEC + CPU (x2.6) |

The NVDEC engine is the limit: there is one engine, with three sessions. The hybrid path adds CPU decoders.

## Caveats
- When a clip runs past the end of a short video, mmaction loops to the start and forebay repeats the last frame.
- forebay crops first and then resizes on the GPU. mmaction resizes the whole frame with cv2 bilinear and then crops. The pixels agree up to interpolation.
- On this machine, with one NVDEC engine, throughput beats decord only with the hybrid path or a decoded pool.
