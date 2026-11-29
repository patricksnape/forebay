# Face alignment clips: STAR augmentation on 300VW

## What the canonical loader does
ZhenglinZhou/STAR (ported in `reference.py`), applied per clip: `Flip` with probability 0.5 using 300W's 68-point flip mapping; the face crop matrix; `GetRandomGeometryMatrix` with normal draws (rotation sigma 18 degrees, scale sigma 0.1, shift sigma 0.05 x size) about the output centre; one cv2 warp of the images and landmarks by the composed matrix.

## The forebay pipeline
Data: 300VW converted to videos in Lance with 2 s face-track units (boxes) and `landmarks.npz` (`bench/loadbench` `convert_300vw`).

```python
--8<-- "zoo/faces_star/forebay_loader.py"
```

`pipeline` reads the videos as they are:

- [`forebay.UnitTable`][forebay.UnitTable] with `box=` gives one unit per face track; [`Pipeline.video`][forebay.Pipeline.video] with `crop=forebay.VideoCrop.UNITS` and `crop_jitter` crops each clip to its box.
- A [`Pipeline.map`][forebay.Pipeline.map] stage (`Landmarks`) gathers each frame's landmarks from `batch["frame"]` and `batch["crop"]` into output pixels with `forebay.geometric.crop_points(..., coords=forebay.Coords.INDEX)`. 300VW stores pixel indices, so the points are index coordinates ([`Coords`][forebay.options.Coords]).
- [`forebay.HFlip(0.5, pairs=FLIP_300W)`][forebay.HFlip] swaps left / right landmarks on a flip; [`forebay.RandomAffine(dist=forebay.Dist.NORMAL)`][forebay.RandomAffine] draws STAR's normal rotation / scale / shift; one draw per clip. The landmarks move as a `forebay.Role.POINTS_INDEX` target.

Two variants for speed: `pipeline_precrop` reads each track pre-cut as its own small video around its face (a bake: the box x 1.2 at 308^2, H.264, keyframe every 0.5 s, so decoding touches about 13% of the source pixels); `pipeline_frames` reads STAR's own pre-extracted JPEG frames through [`forebay.Clips`][forebay.Clips] / [`forebay.ClipUnits`][forebay.ClipUnits], decoding only each face box.

## Checked against the canonical loader
`python zoo/faces_star/check.py w7/lance w7`.

| | STAR | forebay |
|---|---|---|
| flip rate | 0.496 | 0.502 |
| rotation / scale / shift (KS vs STAR's draws) | | 0.014 / 0.011 / 0.006 (< 0.016) |
| augmented clip vs one cv2 warp of the raw clip by the same matrix | | 0.20 uint8 levels mean |
| landmarks vs mapped points | | 3e-5 px |
| right eye corner left of left (upright faces) | 1.0 | 1.0 with pairs; 0.54 without |

## Throughput
300VW, 8-frame 256^2 clips, batch 8. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (STAR clip loader on frame JPEGs, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 116/s | 146/s NVDEC (x1.3); 334/s hybrid NVDEC + CPU (x2.9) | 1,674/s per-track cropped videos (x14); 1,256/s on STAR's own JPEG frames (x11) |

As-is the single NVDEC engine is the limit (3 sessions, adding sessions does not help); hybrid adds CPU decoders.

## Caveats
- This entry reproduces STAR's geometry only; the texture ops are covered in [landmarks_rwsa](landmarks_rwsa.md).
- Landmarks are gathered by a Python `.map` stage from `batch["frame"]` / `batch["crop"]`; there is no declarative per-frame annotation target for video clips.
