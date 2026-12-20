# Optical flow: RAFT FlowAugmentor

## What the canonical loader does
The canonical loader is `core/utils/augmentor.py` from princeton-vl/RAFT, with its draws ported in `reference.py`.

- `color_transform` gives each frame its own `ColorJitter(0.4, 0.4, 0.4, 0.5/3.14)` draw with probability 0.2. Otherwise it applies one draw to the stacked pair.
- `eraser_transform` runs with probability 0.5. It draws 1 or 2 boxes with sides of 50-99 on the second image and fills them with that image's mean colour.
- The spatial part (scale, stretch, crop and flips) uses forebay's geometric ops, which `bench/spec/check_sintel.py` checks.

## The forebay pipeline
```python
--8<-- "zoo/flow_raft/forebay_loader.py"
```

- Two [`forebay.Image`][forebay.Image] sources, `img1` and `img2`, read the frames, and a [`forebay.Tensor`][forebay.Tensor] source reads the `float32` flow field, declared as `role=forebay.Role.VECTOR_FIELD, belongs_to="img1"`.
- [`Pipeline.transform`][forebay.Pipeline.transform] runs [`RandomScaleCrop`][forebay.RandomScaleCrop], [`HFlip`][forebay.HFlip], [`VFlip`][forebay.VFlip], [`ColorJitter`][forebay.ColorJitter] and [`Occlude`][forebay.Occlude] on both images. The flow is a vector-field target, so it moves through the same geometry.
- `ColorJitter` gives the columns after the first their own draws with probability 0.2. `Occlude` is restricted to the second image's column, so its boxes land only on `img2`.

## Checked against the canonical loader
`python zoo/flow_raft/check.py SINTEL_VIEW` runs the check.

| | RAFT | forebay |
|---|---|---|
| asymmetric share | 0.201 | 0.199 |
| eraser applied | 0.502 | 0.503 |
| two boxes per erasure | 0.494 | 0.502 |
| mean box side | 74.6 | 74.6 |
| Sintel batches: symmetric samples share one jitter, boxes only in img2 with one colour, img1 untouched | | yes |

## Throughput
The workload is Sintel pairs with flow at batch 6. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| RAFT FlowDataset (workers 12) | 108/s |  | 2.1 GB | 0.1 GB | 1.29 s |
| forebay as-is (PNG + .flo) | 1,200/s | x11.1 | 0.5 GB | 0.3 GB | 0.33 s |
| forebay primed | 1,633/s | x15.1 | 0.5 GB | 0.3 GB | 0.25 s |
| forebay primed + tuned | 1,612/s | x14.9 | 0.5 GB | 0.3 GB | 0.50 s |

As-is, PNG decode on the CPU (14 of 16 cores) and the GPU (75%) both run near their limits. Primed to FBZC, the GPU sets the pace (91% busy, 8.9 GB/s over PCIe).

## Caveats
- In symmetric samples RAFT jitters the stacked pair, so its contrast uses the pair's mean. forebay applies the same factors to each frame, so its contrast uses each frame's own mean.
- RAFT erases before the spatial transform, placing boxes in source pixels that are then scaled. forebay erases after the crop.
- KITTI, with sparse 16-bit flow, a valid mask and `SparseFlowAugmentor`, is not covered.
