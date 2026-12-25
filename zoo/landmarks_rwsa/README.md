# Face alignment on WFLW: STAR / RwSa training data

## Original loader

RwSa's `data/dataset.AlignmentDataset` with its WFLW data module, which `reference.py` builds
from a checkout of the repo. Per face, cv2 reads the whole JPEG; Flip (p 0.5, WFLW's 98-point
mirror map); one `warpPerspective` by GetRandomGeometryMatrix (normal: rotation sigma 18 degrees,
scale sigma 0.1, shift sigma 0.05) @ GetCropMatrix (the tsv's centre and scale x 200); RandomTexture
(black occlusion 0.4, box blur 0.3, two-sided gamma 0.2, uniform-noise fusion 0.2, grayscale 0.2);
[-1, 1] BGR normalisation; labels: 98 Gaussian heatmaps (sigma 1.5, 64^2) and 9 edge maps (its
bit-exact fast labels, `OLPCR_FAST_LABELS=1`, one OpenCV thread per worker).

## Forebay pipeline

One sample per face, `forebay.Plan(units=forebay.Rows(within="faces"))` +
`forebay.Image()` + `.transform(forebay.CropBox("box"), forebay.Resize((256, 256)))` (only the box is decoded), a `.map` putting the
landmarks into the crop (`forebay.geometric.crop_points(..., coords=forebay.Coords.INDEX)`), declared
`targets={"lmk": forebay.Target(forebay.Role.POINTS_INDEX, belongs_to="image")}`, then
`.transform(HFlip(0.5, pairs=FLIP_WFLW), RandomAffine(18, scale=0.1, translate=(0.05, 0.05),
dist=forebay.Dist.NORMAL), RandomGrayscale(0.2), RandomGamma(((0.25, 1), (1, 4)), 0.2), BoxBlur((0, 12.8),
0.3), RandomNoise((0, 0.5), 0.2), Normalize(0.5, 0.5, bgr=True), Occlude(0.4, (1, 1), (0.1, 0.4),
relative=True, aspect_jitter=0.1, centered=True, fill=0))` and
`.heatmaps(Heatmaps(sigma=1.5, stride=4, snap=True))` (the landmarks' role gives their pixel-index coordinates). Optionally contour heatmaps
(`Heatmaps(sigma=0.75, along=0.5, contours=CONTOURS)`) in place of edge maps.

## Data

WFLW images ingested as is (`forebay.ingest.images`, 6,551 rows); `prepare.py`
turns RwSa's train.tsv into 7,500 faces (image row, crop box, landmarks) and `prepare.py --faces` writes them
as the dataset's region set `faces` (a new manifest version; the images untouched).

## Check

`python zoo/landmarks_rwsa/check.py LANCE META RWSA_REPO TRAIN_TSV IMAGE_DIR`:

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

## Throughput

`python zoo/landmarks_rwsa/bench.py DATASET META_DIR RWSA_REPO TRAIN_TSV IMAGE_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- Edge maps are not produced. Contour heatmaps stretch each landmark along its face part in straight segments, where RwSa
  fits splines: cosine 0.80 to RwSa's edge maps.
- The texture ops run in another order. RwSa: occlusion, blur, gamma, noise, grayscale, in uint8. Forebay: grayscale,
  gamma, blur, noise in float, occlusion last.
- WFLW's landmarks are pixel indices (`forebay.Role.POINTS_INDEX`); as continuous points they would be 1 px off on flips.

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
