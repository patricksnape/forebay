# Face alignment clips: STAR augmentation on 300VW

## What the canonical loader does
`reference.py` ports ZhenglinZhou/STAR and applies it per clip. `Flip` mirrors the clip with probability 0.5, using 300W's 68-point flip mapping. The face crop matrix is then composed with `GetRandomGeometryMatrix`, which uses normal draws about the output centre: rotation sigma 18 degrees, scale sigma 0.1 and shift sigma 0.05 x size. One cv2 warp by the composed matrix moves the images and the landmarks.

## The forebay pipeline
The data is 300VW converted to videos in Lance, with 2 s face-track units (boxes) and `landmarks.npz`. `convert_300vw` in `bench/loadbench` does the conversion.

```python
--8<-- "zoo/faces_star/forebay_loader.py"
```

`pipeline` reads the videos as they are:

- [`forebay.UnitTable`][forebay.UnitTable] with boxes gives one unit per face track. [`Pipeline.video`][forebay.Pipeline.video] crops each clip to its unit's box, with jitter.
- A [`Pipeline.map`][forebay.Pipeline.map] stage, `Landmarks`, gathers each frame's landmarks using `batch["frame"]` and `batch["crop"]`, and maps them into output pixels with `forebay.geometric.crop_points`. 300VW stores pixel indices, so the points are index coordinates ([`Coords`][forebay.options.Coords]).
- [`forebay.HFlip`][forebay.HFlip] swaps the left and right landmarks on a flip, using the 300W pairs. [`forebay.RandomAffine`][forebay.RandomAffine] with normal draws reproduces STAR's rotation, scale and shift. There is one draw per clip, and the landmarks move with it as a `forebay.Role.POINTS_INDEX` target.

Two variants are there for speed. `pipeline_precrop` reads each track pre-cut as its own small video around its face. This is a primed dataset: the box x 1.2 at 308^2, H.264, with a keyframe every 0.5 s, so decoding touches about 13% of the source pixels. `pipeline_frames` reads STAR's own pre-extracted JPEG frames through [`forebay.Clips`][forebay.Clips] and [`forebay.ClipUnits`][forebay.ClipUnits], and decodes only each face box.

## Checked against the canonical loader
`python zoo/faces_star/check.py w7/lance w7` runs the check.

| | STAR | forebay |
|---|---|---|
| flip rate | 0.496 | 0.502 |
| rotation / scale / shift (KS vs STAR's draws) | | 0.014 / 0.011 / 0.006 (< 0.016) |
| augmented clip vs one cv2 warp of the raw clip by the same matrix | | 0.20 uint8 levels mean |
| landmarks vs mapped points | | 3e-5 px |
| right eye corner left of left (upright faces) | 1.0 | 1.0 with pairs; 0.54 without |

## Throughput
The workload is 300VW as 8-frame 256^2 clips at batch 8. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (STAR clip loader on frame JPEGs, 12 workers) | as-is | primed + tuned |
|---|---|---|
| 116/s | 146/s NVDEC (x1.3); 334/s hybrid NVDEC + CPU (x2.9) | 1,674/s per-track cropped videos (x14); 1,256/s on STAR's own JPEG frames (x11) |

As-is, the single NVDEC engine is the limit. It runs 3 sessions, and adding sessions does not help. The hybrid path adds CPU decoders.

## Caveats
- This entry reproduces STAR's geometry only. [landmarks_rwsa](landmarks_rwsa.md) covers the texture ops.
- A Python map stage gathers the landmarks from `batch["frame"]` and `batch["crop"]`. There is no declarative per-frame annotation target for video clips.
