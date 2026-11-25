# Face alignment clips: STAR augmentation on 300VW

Canonical (ZhenglinZhou/STAR, ported in reference.py): Flip p 0.5 with 300W's 68-point
flip_mapping, face crop matrix, GetRandomGeometryMatrix with normal draws (rotation sigma 18
degrees, scale sigma 0.1, shift sigma 0.05 x size) about the output centre, one cv2 warp of image
and landmarks by the composed matrix. Applied per clip.

Data: 300VW, bench/loadbench convert_300vw (videos in Lance, 2 s face-track units with boxes,
landmarks.npz). forebay: `Plan(units=UnitTable(..., box=))`, `.video(crop="units",
crop_jitter=(0.1, 0.05))`, a `.map` that gathers each frame's landmarks into output pixels, then
`.augment(fb.HFlip(0.5, pairs=FLIP_300W), fb.RandomAffine(18, translate=(0.05, 0.05), scale=0.1,
dist="normal"), columns=("video",), targets={"lmk": "points"})`.

Check (`python zoo/faces_star/check.py w7/lance w7`):
| | STAR | forebay |
|---|---|---|
| flip rate | 0.496 | 0.502 |
| rotation / scale / shift (KS vs STAR's draws) | | 0.014 / 0.011 / 0.006 (< 0.016) |
| augmented clip vs one cv2 warp of the raw clip by the same matrix | | 0.20 uint8 levels mean |
| landmarks vs mapped points | | 3e-5 px |
| right eye corner left of left (upright faces) | 1.0 | 1.0 with pairs; 0.54 without |

Gaps found:
- FIXED: HFlip `pairs` (left / right landmarks swapped on flip), RandomAffine `dist="normal"`,
  augment of video clips with point targets (one draw per clip; geometric.apply `size=`).
- OPEN: STAR's texture ops (occlusion box distribution, box blur, two-sided gamma, uniform-noise
  fusion) are not forebay ops (RandomErasing / GaussianBlur / RandomGamma differ in details).
- OPEN (sub-pixel): STAR flips the source (x' = w - 1 - x) before the crop; forebay within it.
- Landmarks are gathered by a Python .map from batch["frame"] / ["crop"]; a per-frame annotation
  target for video clips would make this declarative.
