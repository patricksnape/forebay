# Optical flow: RAFT FlowAugmentor

## What the canonical loader does
princeton-vl/RAFT `core/utils/augmentor.py` (draws ported in `reference.py`).

- `color_transform`: with probability 0.2 each frame gets its own `ColorJitter(0.4, 0.4, 0.4, 0.5/3.14)` draw, otherwise one draw is applied to the stacked pair.
- `eraser_transform`: with probability 0.5, 1 or 2 boxes with sides 50-99 on the second image, filled with that image's mean colour.
- The spatial part (scale, stretch, crop, flips) is forebay's geometric ops, checked in `bench/spec/check_sintel.py`.

## The forebay pipeline
```python
--8<-- "zoo/flow_raft/forebay_loader.py"
```

- Two [`Pipeline.image`][forebay.Pipeline.image] columns (`img1`, `img2`) and a [`Pipeline.tensor`][forebay.Pipeline.tensor] column for the `float32` flow field.
- [`Pipeline.augment`][forebay.Pipeline.augment] runs [`RandomScaleCrop`][forebay.RandomScaleCrop], [`HFlip`][forebay.HFlip], [`VFlip`][forebay.VFlip], [`ColorJitter`][forebay.ColorJitter] and [`Occlude`][forebay.Occlude] on both images; `targets={"flow": forebay.Role.VECTOR_FIELD}` moves the flow through the same geometry.
- `ColorJitter(asymmetric=0.2)` gives the columns after the first their own draws with probability 0.2. `Occlude(columns=("img2",))` restricts the boxes to the second image.

## Checked against the canonical loader
`python zoo/flow_raft/check.py SINTEL_VIEW`.

| | RAFT | forebay |
|---|---|---|
| asymmetric share | 0.201 | 0.199 |
| eraser applied | 0.502 | 0.503 |
| two boxes per erasure | 0.494 | 0.502 |
| mean box side | 74.6 | 74.6 |
| Sintel batches: symmetric samples share one jitter, boxes only in img2 with one colour, img1 untouched | | yes |

## Throughput
Sintel pairs + flow, batch 6. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (RAFT FlowDataset, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 58/s | 640/s (x11.1) | 1,110/s (x19.2) |

As-is is bound by CPU PNG decode; baked (FBZC storage) is GPU-bound (augment and warp kernels, PCIe).

## Caveats
- In symmetric samples RAFT jitters the stacked pair, so contrast uses the pair's mean; forebay applies the same factors per frame (per-frame mean).
- RAFT erases before the spatial transform (boxes in source pixels, then scaled); forebay erases after the crop.
- KITTI (sparse 16-bit flow with a valid mask, `SparseFlowAugmentor`) is not covered.
