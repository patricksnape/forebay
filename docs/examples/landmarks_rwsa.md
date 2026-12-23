# Face alignment on WFLW: STAR / RwSa training data

## What the canonical loader does
The canonical loader is RwSa's `data/dataset.AlignmentDataset` with its WFLW data module, which `reference.py` builds from a checkout of the repo. For each face:

- cv2 reads the whole JPEG.
- `Flip` mirrors it with p 0.5, using WFLW's 98-point mirror map.
- One `warpPerspective` applies `GetRandomGeometryMatrix` @ `GetCropMatrix`. The geometry draws are normal, with rotation sigma 18 degrees, scale sigma 0.1 and shift sigma 0.05. The crop uses the tsv's centre and its scale x 200.
- `RandomTexture` applies black occlusion (0.4), box blur (0.3), two-sided gamma (0.2), uniform-noise fusion (0.2) and grayscale (0.2).
- The image is normalised to [-1, 1] in BGR.

The labels are 98 Gaussian heatmaps (sigma 1.5, 64^2) and 9 edge maps. They come from RwSa's bit-exact fast labels (`OLPCR_FAST_LABELS=1`), with one OpenCV thread per worker.

## The forebay pipeline
The WFLW images are ingested as they are with `forebay.tools.ingest_images`, giving 6,551 rows. `prepare.py` turns RwSa's `train.tsv` into 7,500 face units, each with an image row, a crop box and landmarks.

```python
--8<-- "zoo/landmarks_rwsa/forebay_loader.py"
```

- [`forebay.Image`][forebay.Image] reads each face under `Plan(units=forebay.Rows(crop="box"))`: one sample per row, cropped to the box in the row's columns `box_x0` .. `box_y1`. Only the box is decoded, using libjpeg-turbo's region decode and DCT scaling.
- A [`Pipeline.map`][forebay.Pipeline.map] stage maps the 98 landmarks into the crop with `forebay.geometric.crop_points`, in index coordinates, and declares them a `forebay.Role.POINTS_INDEX` follower of the image ([`forebay.Target`][forebay.Target]), so the transforms move them and the heatmaps read them as pixel indices.
- [`Pipeline.transform`][forebay.Pipeline.transform] runs the whole RwSa augmentation in fused kernels. The ops are [`HFlip`][forebay.HFlip] with the WFLW pairs, [`RandomAffine`][forebay.RandomAffine] with normal draws, [`RandomGrayscale`][forebay.RandomGrayscale], [`RandomGamma`][forebay.RandomGamma] with two ranges, [`BoxBlur`][forebay.BoxBlur], [`RandomNoise`][forebay.RandomNoise], [`Normalize`][forebay.Normalize] in BGR order, and [`Occlude`][forebay.Occlude] with relative, centred boxes and a constant fill.
- [`Pipeline.heatmaps`][forebay.Pipeline.heatmaps] with [`forebay.Heatmaps`][forebay.Heatmaps] draws the 98 heatmaps on the GPU at sigma 1.5 and stride 4. It snaps each peak to an integer pixel, which matches RwSa's encoder. Optional contour heatmaps, at sigma 0.75 and stretched by 0.5 along each face contour, stand in for the edge maps.

The outputs are `batch["image"]` as `float32 [B, 3, 256, 256]`, `batch["lmk"]` as `[B, 98, 2]` in output pixels, and `batch["heatmap"]` as `[B, 98, 64, 64]`.

## Checked against the canonical loader
`python zoo/landmarks_rwsa/check.py DATASET META RWSA_REPO TRAIN_TSV IMAGE_DIR` runs the check.

| | RwSa | forebay |
|---|---|---|
| flip / occlusion / grayscale rate | 0.503 / 0.405 / 0.2 | 0.502 / 0.400 / 0.200 |
| rotation / scale (KS vs RwSa's draws) | | 0.014 / 0.011 (< 0.016) |
| gamma / noise alpha (KS) | | 0.003 / 0.003 |
| occlusion box sides (quantiles) / box blur size (TV) | | within 2 px (RwSa: odd sides) / 0.008 |
| unaugmented face vs RwSa's crop | | 0.06 uint8 levels mean; landmarks 3e-4 px |
| augmented face vs one cv2 warp of the unaugmented one | | 0.08 levels; landmarks 5e-5 px |
| heatmaps vs RwSa's encoder on the same landmarks | | 3e-8 |
| contour heatmaps vs RwSa's edge maps (union, cosine) | | 0.80 |

## Throughput
The workload is WFLW faces at 256^2 with 98 heatmaps, batch 32. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| RwSa AlignmentDataset, heatmaps + edge maps (workers 12) | 988/s |  | 3.9 GB | 0.2 GB | 1.24 s |
| RwSa AlignmentDataset, heatmaps only (workers 12) | 993/s | x1.0 | 4.3 GB | 0.2 GB | 1.29 s |
| forebay (face box decode, fused augment, GPU heatmaps) | 19,107/s | x19.3 | 0.3 GB | 0.3 GB | 0.10 s |
| forebay + contour heatmaps | 16,480/s | x16.7 | 0.4 GB | 0.2 GB | 0.08 s |
| forebay tuned | 20,933/s | x21.2 | 0.0 GB | 0.0 GB | 0.08 s |

There is no primed column, because the face boxes are in source pixels and priming with downscaling would move them. JPEG decode is the limit.

## Caveats
- Edge maps are not implemented. Contour heatmaps stretch each landmark along its face part with straight segments, where RwSa fits splines. Their cosine similarity to RwSa's edge maps is 0.80.
- The texture ops run in a different order. RwSa applies occlusion, blur, gamma, noise and grayscale in uint8. forebay applies grayscale, gamma, blur and noise in float, and occlusion last.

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

- without the edge-map labels, which forebay's batch does not hold; the bench has an extra row with them
- one OpenCV thread for each worker, and persistent workers
