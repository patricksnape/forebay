# Group LVIS detection images { #detection-lvis-with-detectron2-repeat-factor-sampling-and-aspect-grouping }

LVIS has over a thousand object categories, and many appear in only a few images.
detectron2 trains on it by repeating images with rare categories and by batching images of
the same orientation to reduce padding. This example does both, and moves the boxes and
polygons with each image.

## What the original loader does { #what-the-canonical-loader-does }

detectron2 needs a compiled install, so `reference.py` ports the parts that decide what is
loaded. They come from `data/samplers/distributed_sampler.py`, `data/common.py` and
`data/dataset_mapper.py`.

1. **Repeat rare images.** `RepeatFactorTrainingSampler` gives each category `c` the
   repeat factor `r(c) = max(1, sqrt(t / f(c)))`. Here `f(c)` is the share of images that
   contain `c`, and `t` is 0.001. An image takes the largest factor of its categories.
2. **Round per epoch.** A factor of 1.3 cannot be used directly. `_get_epoch_indices`
   rounds it at random, to `floor(r) + (U < frac)`, so an epoch holds `sum(r)` samples on
   average.
3. **Group by shape.** `AspectRatioGroupedDataset` fills each batch either with images
   wider than they are tall or with the others.
4. **Resize and pad.** `ResizeShortestEdge` draws the length of the short side from 640 to
   800, with the long side at most 1333. A random flip follows.
   `ImageList.from_tensors(size_divisibility=32)` pads each batch to its largest image.

## The Forebay pipeline

The data is the part of the LVIS v1 validation set whose images are in COCO val2017, 4,752
annotated images.

```sh
python zoo/detection_lvis/prepare.py COCO_VAL2017 LVIS_V1_VAL_JSON OUT
```

The categories of each image become an annotation set of
[`Tags`][forebay.annotations.Tags] called `lvis`. The plan then does steps 1 to 3.

```python
plan = forebay.Plan(
    forebay.Dataset("OUT"),
    global_batch_size=16,
    seed=0,
    weights=forebay.RepeatFactor("cats", thresh=0.001),
    batching=forebay.Homogeneous("orient"),
    shuffle=forebay.StorageWindow(reuse=8, pool_mb=128, block_mb=8),
)
```

[`forebay.RepeatFactor`][forebay.RepeatFactor] computes the same factors as detectron2,
and an epoch holds `sum(r)` samples. [`forebay.Homogeneous`][forebay.Homogeneous] keeps
one orientation in each batch. A rule like this chooses samples together, so it needs the
[`forebay.StorageWindow`][forebay.StorageWindow].

### Images of different sizes in one batch

`train_pipeline` adds `ResizeShortestEdge` to [`forebay.Image`][forebay.Image]. The images
in a batch then have different sizes. Forebay places each at the top left of a shared
canvas and fills the rest with zeros. The canvas is the size of the largest image, rounded
up to a multiple of 32. Forebay works it out from the sizes in the manifest, before it
reads any image. `batch["image_size"]` holds the height and width of each image inside the
canvas.

### Boxes and polygons

`instances_pipeline` adds a map stage, `Instances`. For each image, `batch["crop"]` gives
the rectangle of the source it came from and `batch["flip"]` says whether it was mirrored.
The stage passes both to `forebay.geometric.crop_boxes` and `crop_points` to move the
annotations. [`forebay.source_rows`][forebay.source_rows] tells it which annotations
belong to each row.

<details markdown="1">
<summary>The complete loader</summary>

```python
--8<-- "zoo/detection_lvis/forebay_loader.py"
```

</details>

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/detection_lvis/check.py OUT` runs both over 4 epochs in batches of 16.

| | detectron2 | Forebay |
|---|---|---|
| repeat factors | mean 1.078 | identical (max diff 0) |
| mean uses per image per epoch | 1.078 | 1.081 |
| corr(uses, r) over 4 epochs | 0.948 | 0.933 |
| samples with a rare / common / only-frequent category | 3.3 / 18.8 / 77.9% | 3.3 / 18.7 / 78.0% |
| category distribution (TV) | | 0.011 |
| one orientation per batch | 100% | 99.9% |
| image sizes == ResizeShortestEdge(640..800, 1333) output shapes | | 656 / 656 |
| short side uniform over the 6 choices | | yes |
| batch canvas == largest image rounded up to 32; zero padding, images top-left | | yes |
| pixels vs PIL bilinear (detectron2 ResizeTransform) of the (flipped) image | | 0.16 levels mean; flipped 48% |
| box / polygon transform vs detectron2 | | equal to 6e-5 px (1,353 polygons) |

TV is the total variation distance between two distributions. It is 0 when they are
identical and 1 when they have nothing in common.

## Throughput

The workload is repeat-factor sampling with aspect grouping in batches of 16. Rates are
samples per second in steady state, each the median of alternating runs. The machine had
an A100-SXM4-40GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data was in the page
cache. "As-is" reads the source files in place with the default settings. "Primed" reads a
copy of the data prepared with [`prime_for`][forebay.priming.prime_for]. "Tuned" uses the
settings that [`tune`][forebay.tune] measured on this machine.
[Performance](../performance/index.md) describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| detectron2 mapper (workers 12) | 851/s |  | 1.9 GB | 0.1 GB | 0.97 s |
| Forebay as-is (JPEGs in place) | 7,532/s | x8.9 | 1.0 GB | 0.8 GB | 0.38 s |
| Forebay primed + tuned | 9,740/s | x11.4 | 1.0 GB | 0.8 GB | 0.40 s |

The ratios here are too high. The original loader's rate comes from a port that is slower
than the one in `reference.py`, which runs 1.3 times as fast on a desktop.

The CPU sets the pace. Decoding the JPEGs at full size keeps all 16 cores busy, while the
GPU is 56% busy as-is and 75% busy with the primed copy.

Priming adds 29% here, less than in the examples that train on small crops. Most COCO
images are smaller than the 800-pixel short side, so the primed copy stores them at about
their original size.

## Caveats

- Forebay moves the polygons with the image but does not turn them into masks. Your model
  does that.
- The pixel comparison is against PIL's bilinear resize of the fully decoded image.
  Forebay decodes at a reduced DCT scale and resizes on the GPU.

## Upstream
[facebookresearch/detectron2](https://github.com/facebookresearch/detectron2/tree/8b61e102e7708427e039ecd9691bf159f4d34e5d) at commit `8b61e102e7708427e039ecd9691bf159f4d34e5d` (commit of 2026-12-18, the current head; the last release, v0.6, is from 2021).

- The "upstream default" row runs a port: detectron2 needs a compiled install.
- Upstream's own machine settings: 4 workers, batches of 16 images. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| repeat-factor sampling | [`detectron2/data/samplers/distributed_sampler.py`, line 130](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/samplers/distributed_sampler.py#L130-L251) |
| dataset mapper | [`detectron2/data/dataset_mapper.py`, line 144](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/dataset_mapper.py#L144-L186) |
| image reading | [`detectron2/data/detection_utils.py`, line 166](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/detection_utils.py#L166-L186) |
| resize (Pillow) | [`detectron2/data/transforms/transform.py`, line 94](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/transforms/transform.py#L94-L147) |
| batches by aspect ratio | [`detectron2/data/common.py`, line 302](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/common.py#L302-L339) |
| padding, on the GPU | [`detectron2/modeling/meta_arch/rcnn.py`, line 223](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/modeling/meta_arch/rcnn.py#L223-L234) |
| `DataLoader` | [`detectron2/data/build.py`, line 294](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/build.py#L294-L389) |
| workers | [`detectron2/config/defaults.py`, line 115](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/config/defaults.py#L115-L119) |

Where our loader differs from upstream's:

- images only: the boxes and masks are not collated, in any row
- the sampler's epochs come from `reference.py`, which ports its repeat factors and aspect-ratio groups
- pinned batches
