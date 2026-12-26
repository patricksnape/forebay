# Train a facial landmark detector { #face-alignment-on-wflw-star-rwsa-training-data }

A landmark detector learns to find points on a face, such as the corners of the eyes. Its
training data needs more than images: the landmarks must follow every crop, flip and
rotation, and many models learn from a heatmap for each point. This example builds that
input for the WFLW dataset, as RwSa's training code for the STAR detector does.

## What the original loader does { #what-the-canonical-loader-does }

The original is RwSa's `AlignmentDataset`, in `data/dataset`, with its WFLW data module.
`reference.py` builds it from a checkout of the repository. For each face, it takes these
steps.

1. Read the whole JPEG with cv2.
2. Mirror it with probability 0.5 (`Flip`), using WFLW's mapping for 98 points.
3. Warp it once with `warpPerspective`, by `GetRandomGeometryMatrix` @ `GetCropMatrix`.
   The random part has normal draws with standard deviations of 18 degrees for rotation,
   0.1 for scale and 0.05 for shift. The crop uses the centre from the `.tsv` file and its
   scale times 200.
4. Change the texture (`RandomTexture`). The probabilities are 0.4 for a black box, 0.3
   for box blur, 0.2 for gamma in either direction, 0.2 for mixing in uniform noise, and
   0.2 for grayscale.
5. Normalise to [-1, 1] in BGR order.

The labels are 98 Gaussian heatmaps of 64 x 64 with a sigma of 1.5, and 9 edge maps. They
come from RwSa's fast label code, which is bit-exact (`OLPCR_FAST_LABELS=1`), with one
OpenCV thread per worker.

## The Forebay pipeline

Some WFLW images hold several faces, so an image and a sample are not the same thing.
`forebay.ingest.images` stores the 6,551 images as they are. `prepare.py` turns RwSa's
`train.tsv` into 7,500 faces and writes them as the annotation set `faces`. Each face
names the row of its image and a crop box.

The plan then takes one sample per face, and the first transform crops it to its box.

```python
units = forebay.Rows(within="faces")
crop = forebay.CropBox("box")
```

[`forebay.Image`][forebay.Image] decodes only the box around each face. It uses
libjpeg-turbo's region decoding and DCT scaling.

### Move the landmarks with the face

A [`Pipeline.map`][forebay.Pipeline.map] stage calls `forebay.geometric.crop_points` to
move the 98 landmarks from the image into the crop. It declares them with a
[`forebay.Target`][forebay.Target] of role `forebay.Role.POINTS_INDEX` that belongs to the
image. WFLW stores pixel indices, and this role tells the later stages so. The transforms
move the points with the image, and the heatmaps read them as pixel indices.

### Augment and draw the heatmaps

[`Pipeline.transform`][forebay.Pipeline.transform] runs all of RwSa's augmentation in
fused kernels.

| RwSa | Forebay |
|---|---|
| flip | [`HFlip`][forebay.HFlip] with the WFLW pairs |
| geometry | [`RandomAffine`][forebay.RandomAffine] with normal draws |
| grayscale | [`RandomGrayscale`][forebay.RandomGrayscale] |
| gamma | [`RandomGamma`][forebay.RandomGamma] with two ranges, one to brighten and one to darken |
| box blur | [`BoxBlur`][forebay.BoxBlur] |
| noise | [`RandomNoise`][forebay.RandomNoise] |
| normalisation | [`Normalize`][forebay.Normalize] with `bgr=True` |
| black box | [`Occlude`][forebay.Occlude] with relative, centred boxes and a constant fill |

[`Pipeline.heatmaps`][forebay.Pipeline.heatmaps] with
[`forebay.Heatmaps`][forebay.Heatmaps] draws the 98 heatmaps on the GPU, at a sigma of 1.5
and a stride of 4. `snap=True` moves each peak to a whole pixel, as RwSa's encoder does.

RwSa's edge maps have no equivalent. As a stand-in, `contours=True` adds *contour
heatmaps*, with a sigma of 0.75 and stretched by 0.5 along each contour of the face.

| Output | Shape | What it holds |
|---|---|---|
| `batch["image"]` | `[B, 3, 256, 256]`, `float32` | the faces, BGR in [-1, 1] |
| `batch["lmk"]` | `[B, 98, 2]` | the landmarks in output pixels |
| `batch["heatmap"]` | `[B, 98, 64, 64]` | one heatmap per landmark |

<details markdown="1">
<summary>The complete loader</summary>

```python
--8<-- "zoo/landmarks_rwsa/forebay_loader.py"
```

</details>

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/landmarks_rwsa/check.py DATASET META RWSA_REPO TRAIN_TSV IMAGE_DIR` runs the
check.

| | RwSa | Forebay |
|---|---|---|
| flip / occlusion / grayscale rate | 0.503 / 0.405 / 0.2 | 0.502 / 0.400 / 0.200 |
| rotation / scale (KS vs RwSa's draws) | | 0.014 / 0.011 (< 0.016) |
| gamma / noise alpha (KS) | | 0.003 / 0.003 |
| occlusion box sides (quantiles) / box blur size (TV) | | within 2 px (RwSa: odd sides) / 0.008 |
| unaugmented face vs RwSa's crop | | 0.06 uint8 levels mean; landmarks 3e-4 px |
| augmented face vs one cv2 warp of the unaugmented one | | 0.08 levels; landmarks 5e-5 px |
| heatmaps vs RwSa's encoder on the same landmarks | | 3e-8 |
| contour heatmaps vs RwSa's edge maps (union, cosine) | | 0.80 |

KS and TV both measure how far apart two distributions are, and are 0 when they match. KS
is the largest gap between the cumulative distributions, and TV the total variation
distance.

## Throughput

The workload is WFLW faces at 256 x 256 with 98 heatmaps, in batches of 32.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 206/s | 0.07× | 7.83 GiB | 0.02 GiB | 6.42 s |
    | Optimised PyTorch (16 workers) | 2,789/s | 1.00× | 2.12 GiB | 0.24 GiB | 1.30 s |
    | Forebay default | 18,437/s | 6.61× | 0.35 GiB | 0.19 GiB | 0.07 s |
    | Forebay tuned | 19,266/s | 6.91× | 0.36 GiB | 0.06 GiB | 0.07 s |
    | Original loader + edge maps | 176/s | — | 8.00 GiB | 0.04 GiB | 6.30 s |
    | Forebay default + contour heatmaps | 18,066/s | — | 0.36 GiB | 0.35 GiB | 0.13 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 22.86/s | 0.02× | 4.14 GiB | 0.05 GiB | 17.98 s |
    | Optimised PyTorch (12 workers) | 1,330/s | 1.00× | 0.91 GiB | 0.17 GiB | 1.14 s |
    | Forebay default | 14,605/s | 10.98× | 0.34 GiB | 0.16 GiB | 0.12 s |
    | Forebay tuned | 15,236/s | 11.46× | 0.34 GiB | 0.06 GiB | 0.11 s |
    | Original loader + edge maps | 26.01/s | — | 3.63 GiB | 0.04 GiB | 20.03 s |
    | Forebay default + contour heatmaps | 13,916/s | — | 0.34 GiB | 0.31 GiB | 0.13 s |

<!-- /zoo:rates -->

The face boxes use coordinates in the original images. The benchmark keeps the original resolution.

## Caveats

- **Edge maps are not implemented.** The contour heatmaps join the landmarks of each part
  of the face with straight segments, where RwSa fits splines. Their cosine similarity to
  RwSa's edge maps is 0.80.
- **The texture operations run in another order.** RwSa applies the black box, blur,
  gamma, noise and grayscale, in that order, to `uint8` pixels. Forebay applies grayscale,
  gamma, blur and noise in floating point, and the black box last.

## Upstream
[ca-joe-yang/regression-without-softarg](https://github.com/ca-joe-yang/regression-without-softarg/tree/b391d21aae976fdeecbc22285aae8702faecd00e) at commit `b391d21aae976fdeecbc22285aae8702faecd00e` (commit of 2025-07-31, the current head; no releases).

- The "upstream default" row runs its dataset and augmentation classes, imported from a clone.
- Upstream's own machine settings: 16 workers, `pin_memory=True`; they do not persist. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`data/dataset.py`, line 259](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/data/dataset.py#L259-L313) |
| edge maps | [`data/dataset.py`, line 118](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/data/dataset.py#L118-L136) |
| augmentation | [`data/augmentation.py`, line 56](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/data/augmentation.py#L56-L74) |
| heatmaps | [`data/encoder_default.py`, line 21](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/data/encoder_default.py#L21-L38) |
| `DataLoader` | [`data/base_datamodule.py`, line 53](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/data/base_datamodule.py#L53-L56) |
| workers | [`configs/__init__.py`, line 12](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/configs/__init__.py#L12) |
| WFLW flips and contours | [`data/data_WFLW/datamodule.py`, line 3](https://github.com/ca-joe-yang/regression-without-softarg/blob/b391d21aae976fdeecbc22285aae8702faecd00e/data/data_WFLW/datamodule.py#L3-L45) |

Where our loader differs from upstream's:

- without the edge-map labels, which Forebay's batch does not hold; the bench has an extra row with them
- one OpenCV thread for each worker, and persistent workers
