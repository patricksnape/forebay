# Sample face tracks from video { #face-alignment-clips-star-augmentation-on-300vw }

To train a facial landmark model on video, you need short clips that follow one face, with
the landmarks in the right place in every frame. This example cuts such clips from the
300VW videos and applies the geometric augmentation of STAR, a landmark detector.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` ports the augmentation from ZhenglinZhou/STAR and applies it to a whole
clip at a time.

- `Flip` mirrors the clip with probability 0.5. It swaps the left and right landmarks
  using 300W's mapping for 68 points.
- `GetRandomGeometryMatrix` draws a rotation, a scale and a shift from normal
  distributions, about the centre of the output. The standard deviations are 18 degrees,
  0.1 and 0.05 times the size.
- One cv2 warp combines that matrix with the crop around the face. It moves the images and
  the landmarks together.

## The Forebay pipeline

The data is 300VW converted to videos in Lance by `convert_300vw` in `bench/loadbench`. It
comes with face tracks of 2 seconds, each a span of time with a box around the face, and
with the landmarks in `landmarks.npz`.

The tracks are an [annotation set](../guides/annotations.md) of spans with boxes. The plan
takes one clip from each track. The first transform crops it to the track's box.

```python
units = forebay.Clips(frames=8, stride=1, within="tracks")
crop = forebay.CropBox("box", jitter=(0.1, 0.05))
```

[`forebay.Video`][forebay.Video] decodes the clip, and three more steps follow in
`pipeline`.

1. **Find the landmarks.** A [`Pipeline.map`][forebay.Pipeline.map] stage, `Landmarks`,
   looks up the landmarks of each frame with `batch["frame"]`. It uses `batch["crop"]` and
   `forebay.geometric.crop_points` to turn them into output pixels.
2. **Say what they are.** 300VW stores pixel indices, where an integer is the centre of a
   pixel ([`Coords`][forebay.options.Coords]). The stage declares this with
   `targets={"lmk": forebay.Target(forebay.Role.POINTS_INDEX, belongs_to="video")}`. Later
   transforms then move the landmarks with the video.
3. **Augment.** [`forebay.HFlip`][forebay.HFlip] swaps the left and right landmarks with
   the 300W pairs. [`forebay.RandomAffine`][forebay.RandomAffine] with normal draws gives
   STAR's rotation, scale and shift. Each clip gets one draw, so all its frames move
   alike.

### Two faster ways to store the faces

Most of each video frame is not the face. The loader has two variants that read less.

| Function | What it reads |
|---|---|
| `pipeline` | The original videos. |
| `pipeline_precrop` | A primed dataset with one small video per track, cut around the face. Each is the box enlarged 1.2 times, at 308 x 308 in H.264, with a keyframe every 0.5 s. Decoding touches about 13% of the source pixels. |
| `pipeline_frames` | The JPEG frames that STAR extracts, one row per frame. [`forebay.Image`][forebay.Image] reads them under `forebay.Clips(group="track")` and decodes only the box around each face. |

<details markdown="1">
<summary>The complete loader</summary>

```python
--8<-- "zoo/faces_star/forebay_loader.py"
```

</details>

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/faces_star/check.py w7/lance w7` runs the check.

| | STAR | Forebay |
|---|---|---|
| flip rate | 0.496 | 0.502 |
| rotation / scale / shift (KS vs STAR's draws) | | 0.014 / 0.011 / 0.006 (< 0.016) |
| augmented clip vs one cv2 warp of the raw clip by the same matrix | | 0.20 uint8 levels mean |
| landmarks vs mapped points | | 3e-5 px |
| right eye corner left of left (upright faces) | 1.0 | 1.0 with pairs; 0.54 without |

KS is the Kolmogorov-Smirnov statistic, the largest gap between two cumulative
distributions. It is 0 when they match, and the check passes below 0.016. The last row
shows why the landmark pairs matter. Without them, a flipped face has its left and right
eyes the wrong way round.

## Throughput

The workload is 300VW in clips of 8 frames at 256 x 256, in batches of 8. Rates are
samples per second in steady state, each the median of alternating runs. The machine had
an A100-SXM4-40GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data was in the page
cache. "Primed" reads a copy of the data prepared with
[`prime_for`][forebay.priming.prime_for]. [Performance](../performance/index.md) describes
the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| STAR clip loader (workers 12) | 195/s |  | 2.5 GB | 0.1 GB | 1.23 s |
| Forebay (videos, NVDEC) | 411/s | x2.1 | 0.3 GB | 0.7 GB | 0.44 s |
| Forebay (videos, hybrid NVDEC + CPU) | 693/s | x3.5 | 0.2 GB | 0.7 GB | 0.39 s |
| Forebay primed: per-track cropped videos (hybrid) | 2,322/s | x11.9 | 0.3 GB | 0.5 GB | 0.35 s |
| Forebay on STAR's JPEG frames (image clips) | 3,220/s | x16.5 | 0.4 GB | 0.0 GB | 0.13 s |

On the original videos, NVDEC is the limit. By default Forebay opens one decoder session
per NVDEC engine, which keeps the A100's five engines about 84% busy. Hybrid decoding adds
CPU decoders beside them. The cropped videos and the JPEG frames have far fewer pixels to
decode.

## Caveats

- This example covers STAR's geometry only. See [Train a facial landmark
  detector](landmarks_rwsa.md) for the changes to texture.
- You need a map stage to gather the landmarks for each frame of a video clip. An
  annotation set cannot deliver a target per frame.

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
