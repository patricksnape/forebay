# Face alignment clips: STAR augmentation on 300VW

Canonical (ZhenglinZhou/STAR, ported in reference.py): Flip p 0.5 with 300W's 68-point
flip_mapping, face crop matrix, GetRandomGeometryMatrix with normal draws (rotation sigma 18
degrees, scale sigma 0.1, shift sigma 0.05 x size) about the output centre, one cv2 warp of image
and landmarks by the composed matrix. Applied per clip.

Data: 300VW, bench/loadbench convert_300vw (videos in Lance, 2 s face tracks with boxes in units.json,
landmarks.npz); `prepare.py META` indexes the Lance datasets in place and writes the tracks as annotation sets (a
span and box per track over the videos; a track number and box per frame over the JPEG frames). forebay:
`Plan(units=forebay.Clips(frames=8, stride=1, within="tracks", crop="box", jitter=(0.1, 0.05)))`,
`forebay.Video()`, a `.map` that gathers each frame's landmarks into output pixels (declared `targets={"lmk":
forebay.Target(forebay.Role.POINTS_INDEX, belongs_to="video")}`), then `.transform(forebay.HFlip(0.5,
pairs=FLIP_300W), forebay.RandomAffine(18, translate=(0.05, 0.05), scale=0.1, dist=forebay.Dist.NORMAL),
columns=("video",))`.

The JPEG-frame variant (`pipeline_frames`) is `forebay.Clips(frames=8, group="track", crop="box", jitter=(0.1,
0.05))` with `forebay.Image()`: a clip is a run of frame rows of one track.

Check (`python zoo/faces_star/check.py w7/lance w7`):
| | STAR | forebay |
|---|---|---|
| flip rate | 0.496 | 0.502 |
| rotation / scale / shift (KS vs STAR's draws) | | 0.014 / 0.011 / 0.006 (< 0.016) |
| augmented clip vs one cv2 warp of the raw clip by the same matrix | | 0.20 uint8 levels mean |
| landmarks vs mapped points | | 3e-5 px |
| right eye corner left of left (upright faces) | 1.0 | 1.0 with pairs; 0.54 without |

Gaps found:
- FIXED: HFlip `pairs` (left / right landmarks swapped on flip), RandomAffine `dist=forebay.Dist.NORMAL`,
  augment of video clips with point targets (one draw per clip; geometric.apply `size=`).
- FIXED: landmarks were in continuous coordinates while 300VW stores pixel indices (1 px off
  after a flip); `points_index` and `crop_points(coords=forebay.Coords.INDEX)`.
- FIXED: STAR's texture ops exist as general ops (BoxBlur, RandomNoise, RandomGamma ranges,
  Occlude boxes and fill; see landmarks_rwsa); this entry still benches the geometry only.
- Landmarks are gathered by a Python .map from batch["frame"] / ["crop"]; a per-frame annotation
  target for video clips would make this declarative.

## Upstream
[ZhenglinZhou/STAR](https://github.com/ZhenglinZhou/STAR/tree/9b125749b0d35766ed83d047036d1aa5e384984c) at commit `9b125749b0d35766ed83d047036d1aa5e384984c` (commit of 2024-06-06, the current head; no releases).

- The "upstream default" row runs a port, because STAR reads single images and this entry reads clips.
- Upstream's own machine settings: 16 workers; they do not persist. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`lib/dataset/alignmentDataset.py`, line 260](https://github.com/ZhenglinZhou/STAR/blob/9b125749b0d35766ed83d047036d1aa5e384984c/lib/dataset/alignmentDataset.py#L260-L316) |
| image reading | [`lib/dataset/alignmentDataset.py`, line 169](https://github.com/ZhenglinZhou/STAR/blob/9b125749b0d35766ed83d047036d1aa5e384984c/lib/dataset/alignmentDataset.py#L169-L190) |
| augmentation | [`lib/dataset/augmentation.py`, line 9](https://github.com/ZhenglinZhou/STAR/blob/9b125749b0d35766ed83d047036d1aa5e384984c/lib/dataset/augmentation.py#L9-L73) |
| random similarity | [`lib/dataset/augmentation.py`, line 138](https://github.com/ZhenglinZhou/STAR/blob/9b125749b0d35766ed83d047036d1aa5e384984c/lib/dataset/augmentation.py#L138-L203) |
| `DataLoader` | [`lib/utility.py`, line 61](https://github.com/ZhenglinZhou/STAR/blob/9b125749b0d35766ed83d047036d1aa5e384984c/lib/utility.py#L61-L97) |
| batch size, workers and augmentation settings | [`conf/alignment.py`, line 43](https://github.com/ZhenglinZhou/STAR/blob/9b125749b0d35766ed83d047036d1aa5e384984c/conf/alignment.py#L43-L52) |

Where our loader differs from upstream's:

- 8 consecutive 300VW frames under one draw, from frames stored as JPEG files
- STAR's flip, crop and random similarity, without its texture augmentation, heatmaps and edge maps: Forebay's batch has none
- pinned batches and persistent workers
