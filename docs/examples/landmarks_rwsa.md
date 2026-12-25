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

The workload is WFLW faces at 256 x 256 with 98 heatmaps, in batches of 32. Rates are
samples per second in steady state, each the median of alternating runs. The machine had
an A100-SXM4-80GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data was in the page
cache. "Tuned" uses the settings that [`tune`][forebay.tune] measured on this machine.
[Performance](../performance/index.md) describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| RwSa AlignmentDataset, heatmaps + edge maps (workers 12) | 988/s |  | 3.9 GB | 0.2 GB | 1.24 s |
| RwSa AlignmentDataset, heatmaps only (workers 12) | 993/s | x1.0 | 4.3 GB | 0.2 GB | 1.29 s |
| Forebay (face box decode, fused augment, GPU heatmaps) | 19,107/s | x19.3 | 0.3 GB | 0.3 GB | 0.10 s |
| Forebay + contour heatmaps | 16,480/s | x16.7 | 0.4 GB | 0.2 GB | 0.08 s |
| Forebay tuned | 20,933/s | x21.2 | 0.0 GB | 0.0 GB | 0.08 s |

Decoding JPEG is the limit. The table has no primed row. Priming would store smaller
images, and the face boxes are in the pixels of the originals.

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
