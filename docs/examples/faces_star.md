# Face alignment clips: STAR augmentation on 300VW

## What the canonical loader does
`reference.py` ports ZhenglinZhou/STAR and applies it per clip. `Flip` mirrors the clip with probability 0.5, using 300W's 68-point flip mapping. The face crop matrix is then composed with `GetRandomGeometryMatrix`, which uses normal draws about the output centre: rotation sigma 18 degrees, scale sigma 0.1 and shift sigma 0.05 x size. One cv2 warp by the composed matrix moves the images and the landmarks.

## The Forebay pipeline
The data is 300VW converted to videos in Lance, with 2 s face tracks (spans with boxes) and `landmarks.npz`. `convert_300vw` in `bench/loadbench` does the conversion.

```python
--8<-- "zoo/faces_star/forebay_loader.py"
```

`pipeline` reads the videos as they are:

- The face tracks are an [annotation set](../guides/annotations.md) of spans with boxes, and `Plan(units=forebay.Clips(within="tracks", crop="box", jitter=...))` gives one sample per track, each clip cropped to its track's box, with jitter. [`forebay.Video`][forebay.Video] decodes the clip.
- A [`Pipeline.map`][forebay.Pipeline.map] stage, `Landmarks`, gathers each frame's landmarks using `batch["frame"]` and `batch["crop"]`, and maps them into output pixels with `forebay.geometric.crop_points`. 300VW stores pixel indices, so the points are index coordinates ([`Coords`][forebay.options.Coords]), declared with `targets={"lmk": forebay.Target(forebay.Role.POINTS_INDEX, belongs_to="video")}`.
- [`forebay.HFlip`][forebay.HFlip] swaps the left and right landmarks on a flip, using the 300W pairs. [`forebay.RandomAffine`][forebay.RandomAffine] with normal draws reproduces STAR's rotation, scale and shift. There is one draw per clip, and the landmarks move with it as a `forebay.Role.POINTS_INDEX` target.

Two variants are there for speed. `pipeline_precrop` reads each track pre-cut as its own small video around its face. This is a primed dataset: the box x 1.2 at 308^2, H.264, with a keyframe every 0.5 s, so decoding touches about 13% of the source pixels. `pipeline_frames` reads STAR's own pre-extracted JPEG frames, one row per frame, with [`forebay.Image`][forebay.Image] under `forebay.Clips(group="track", crop="box")`, and decodes only each face box.

## Checked against the canonical loader
`python zoo/faces_star/check.py w7/lance w7` runs the check.

| | STAR | Forebay |
|---|---|---|
| flip rate | 0.496 | 0.502 |
| rotation / scale / shift (KS vs STAR's draws) | | 0.014 / 0.011 / 0.006 (< 0.016) |
| augmented clip vs one cv2 warp of the raw clip by the same matrix | | 0.20 uint8 levels mean |
| landmarks vs mapped points | | 3e-5 px |
| right eye corner left of left (upright faces) | 1.0 | 1.0 with pairs; 0.54 without |

## Throughput
The workload is 300VW as 8-frame 256^2 clips at batch 8. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-40GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is Forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is Forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| STAR clip loader (workers 12) | 195/s |  | 2.5 GB | 0.1 GB | 1.23 s |
| Forebay (videos, NVDEC) | 411/s | x2.1 | 0.3 GB | 0.7 GB | 0.44 s |
| Forebay (videos, hybrid NVDEC + CPU) | 693/s | x3.5 | 0.2 GB | 0.7 GB | 0.39 s |
| Forebay primed: per-track cropped videos (hybrid) | 2,322/s | x11.9 | 0.3 GB | 0.5 GB | 0.35 s |
| Forebay on STAR's JPEG frames (image clips) | 3,220/s | x16.5 | 0.4 GB | 0.0 GB | 0.13 s |

As-is, NVDEC is the limit: the default of one session per engine keeps the A100's five engines about 84% busy. The hybrid path adds CPU decoders, and the per-track cropped videos and the JPEG frames decode far less.

## Caveats
- This entry reproduces STAR's geometry only. [landmarks_rwsa](landmarks_rwsa.md) covers the texture ops.
- A Python map stage gathers the landmarks from `batch["frame"]` and `batch["crop"]`. There is no declarative per-frame annotation target for video clips.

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
