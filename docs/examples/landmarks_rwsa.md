# Face alignment on WFLW: STAR / RwSa training data

## What the canonical loader does
RwSa's `data/dataset.AlignmentDataset` with its WFLW data module (`reference.py` builds it from a checkout of the repo). Per face: cv2 reads the whole JPEG; `Flip` (p 0.5, WFLW's 98-point mirror map); one `warpPerspective` by `GetRandomGeometryMatrix` (normal: rotation sigma 18 degrees, scale sigma 0.1, shift sigma 0.05) @ `GetCropMatrix` (the tsv's centre and scale x 200); `RandomTexture` (black occlusion 0.4, box blur 0.3, two-sided gamma 0.2, uniform-noise fusion 0.2, grayscale 0.2); [-1, 1] BGR normalisation. Labels: 98 Gaussian heatmaps (sigma 1.5, 64^2) and 9 edge maps (RwSa's bit-exact fast labels, `OLPCR_FAST_LABELS=1`, one OpenCV thread per worker).

## The forebay pipeline
Data: WFLW images ingested as they are (`forebay.tools.ingest_images_lance`, 6,551 rows); `prepare.py` turns RwSa's `train.tsv` into 7,500 face units (image row, crop box, landmarks).

```python
--8<-- "zoo/landmarks_rwsa/forebay_loader.py"
```

- [`Pipeline.image`][forebay.Pipeline.image] with `clips=forebay.Clips(1, units)` ([`Clips`][forebay.Clips], [`ClipUnits`][forebay.ClipUnits]): one-frame clips with the face box as the unit, so only the box is decoded (libjpeg-turbo region + DCT scaling).
- A [`Pipeline.map`][forebay.Pipeline.map] stage puts the 98 landmarks into the crop (`forebay.geometric.crop_points(..., coords=forebay.Coords.INDEX)`).
- [`Pipeline.augment`][forebay.Pipeline.augment] runs the whole RwSa augmentation in fused kernels: [`HFlip`][forebay.HFlip] with the WFLW pairs, [`RandomAffine`][forebay.RandomAffine] (`dist=forebay.Dist.NORMAL`), [`RandomGrayscale`][forebay.RandomGrayscale], [`RandomGamma`][forebay.RandomGamma] with two ranges, [`BoxBlur`][forebay.BoxBlur], [`RandomNoise`][forebay.RandomNoise], [`Normalize(bgr=True)`][forebay.Normalize] and [`Occlude`][forebay.Occlude] with relative, centred boxes and a constant fill.
- [`Pipeline.heatmaps`][forebay.Pipeline.heatmaps] with [`forebay.Heatmaps(sigma=1.5, stride=4, snap=True)`][forebay.Heatmaps] draws the 98 heatmaps on the GPU, matching RwSa's encoder. Optional contour heatmaps (`Heatmaps(sigma=0.75, along=0.5, contours=CONTOURS)`) stand in for the edge maps.

Outputs: `batch["image"]` `float32 [B, 3, 256, 256]`, `batch["lmk"]` `[B, 98, 2]` (output pixels), `batch["heatmap"]` `[B, 98, 64, 64]`.

## Checked against the canonical loader
`python zoo/landmarks_rwsa/check.py LANCE META RWSA_REPO TRAIN_TSV IMAGE_DIR`.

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
WFLW faces, 256^2 + 98 heatmaps, batch 32. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (RwSa AlignmentDataset, 12 workers) | as-is | tuned |
|---|---|---|
| 309/s (330/s without edge maps) | 10,362/s (x34; 9,736/s with contour heatmaps) | 13,962/s (x45) |

There is no baked column: the face boxes are in source pixels, which a downscaling bake would move. JPEG decode is the limit.

## Caveats
- Edge maps are not implemented. Contour heatmaps stretch each landmark along its face part with straight segments (RwSa fits splines); cosine similarity to RwSa's edge maps is 0.80.
- Texture op order differs: RwSa applies occlusion, blur, gamma, noise, grayscale in uint8; forebay applies grayscale, gamma, blur, noise in float and occlusion last.
