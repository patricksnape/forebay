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

The workload is 300VW in clips of 8 frames at 256 x 256, in batches of 8.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (28 workers) | 216/s | 1.18× | 8.19 GiB | 0.10 GiB | 3.58 s |
    | Optimised PyTorch (11 workers) | 182/s | 1.00× | 1.51 GiB | 0.19 GiB | 1.20 s |
    | Forebay default | 496/s | 2.72× | 0.54 GiB | 0.13 GiB | 0.21 s |
    | Forebay primed | 2,475/s | 13.58× | 0.26 GiB | 0.03 GiB | 0.07 s |
    | Forebay default on the JPEG frames | 2,629/s | — | 0.45 GiB | 0.10 GiB | 0.07 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 118/s | 0.55× | 4.31 GiB | 0.10 GiB | 2.57 s |
    | Optimised PyTorch (12 workers) | 215/s | 1.00× | 0.98 GiB | 0.12 GiB | 1.11 s |
    | Forebay default | 328/s | 1.52× | 0.38 GiB | 0.55 GiB | 0.22 s |
    | Forebay primed | 2,164/s | 10.06× | 0.01 GiB | 0.22 GiB | 0.19 s |
    | Forebay default, NVDEC only | 145/s | — | 0.03 GiB | 0.24 GiB | 0.23 s |
    | Forebay default on the JPEG frames | 1,833/s | — | 0.17 GiB | 0.00 GiB | 0.12 s |

<!-- /zoo:rates -->

The cropped videos and JPEG frames contain fewer pixels to decode than the original videos.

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
