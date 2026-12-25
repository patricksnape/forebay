# Read frame pairs and optical flow { #optical-flow-raft-flowaugmentor }

An optical flow model takes two frames and predicts how far each pixel moves between them.
When you crop, scale or flip the frames, the flow has to change with them. This example
applies RAFT's augmentation to pairs of frames from Sintel.

## What the original loader does { #what-the-canonical-loader-does }

The original is `core/utils/augmentor.py` from princeton-vl/RAFT. `reference.py` ports its
random draws.

- **Colour.** With probability 0.2, `color_transform` gives each frame its own
  `ColorJitter(0.4, 0.4, 0.4, 0.5/3.14)` draw. This is the *asymmetric* case. Otherwise
  both frames share one draw.
- **Occlusion.** With probability 0.5, `eraser_transform` draws one or two boxes on the
  second frame, with sides of 50 to 99 pixels. It fills them with the mean colour of that
  frame.
- **Geometry.** RAFT then scales, stretches, crops and flips the pair.
  `bench/spec/check_sintel.py` checks Forebay's geometric operations separately, and the
  reference uses them for this part.

## The Forebay pipeline

```python
--8<-- "zoo/flow_raft/forebay_loader.py"
```

Two [`forebay.Image`][forebay.Image] sources, `img1` and `img2`, read the frames. A
[`forebay.Tensor`][forebay.Tensor] source reads the flow as `float32`.

`role=forebay.Role.VECTOR_FIELD` and `belongs_to="img1"` tell Forebay that the flow
describes the motion of the first image. The geometric transforms then move the flow
through the same crop and flips, and [`Pipeline.transform`][forebay.Pipeline.transform]
only has to name the two images.

| RAFT | Forebay |
|---|---|
| random scale and stretch, then crop | [`RandomScale`][forebay.RandomScale] and [`RandomCrop`][forebay.RandomCrop] |
| flips | [`HFlip`][forebay.HFlip] and [`VFlip`][forebay.VFlip] |
| `color_transform` | [`ColorJitter`][forebay.ColorJitter] with `asymmetric=0.2`, which gives the second image its own draw with probability 0.2 |
| `eraser_transform` | [`Occlude`][forebay.Occlude] with `columns=("img2",)`, which restricts the boxes to the second image |

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/flow_raft/check.py SINTEL_VIEW SINTEL_ROOT` compares the random decisions of
both, then checks batches of Sintel.

| | RAFT | Forebay |
|---|---|---|
| asymmetric share | 0.201 | 0.199 |
| eraser applied | 0.502 | 0.503 |
| two boxes per erasure | 0.494 | 0.502 |
| mean box side | 74.6 | 74.6 |
| Sintel batches: symmetric samples share one jitter, boxes only in img2 with one colour, img1 untouched | | yes |

## Throughput

The workload is Sintel pairs with their flow, in batches of 6. Rates are samples per
second in steady state, each the median of alternating runs. The machine had an
A100-SXM4-80GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data was in the page
cache. "As-is" reads the source files in place with the default settings. "Primed" reads a
copy of the data prepared with [`prime_for`][forebay.priming.prime_for]. "Tuned" uses the
settings that [`tune`][forebay.tune] measured on this machine.
[Performance](../performance/index.md) describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| RAFT FlowDataset (workers 12) | 108/s |  | 2.1 GB | 0.1 GB | 1.29 s |
| Forebay as-is (PNG + .flo) | 1,200/s | x11.1 | 0.5 GB | 0.3 GB | 0.33 s |
| Forebay primed | 1,633/s | x15.1 | 0.5 GB | 0.3 GB | 0.25 s |
| Forebay primed + tuned | 1,612/s | x14.9 | 0.5 GB | 0.3 GB | 0.50 s |

As-is, decoding PNG on the CPU (14 of 16 cores) and the work on the GPU (75% busy) both
run near their limits. The primed copy uses FBZC, Forebay's lossless codec. The GPU then
sets the pace. It is 91% busy and receives 8.9 GB/s over PCIe.

## Caveats

- **Contrast differs slightly for shared draws.** RAFT jitters the two frames as one
  stacked image, so the contrast is relative to the mean of the pair. Forebay applies the
  same factors to each frame, relative to that frame's own mean.
- **The boxes are placed at another point.** RAFT erases before the spatial transform, so
  its boxes are scaled with the image. Forebay erases after the crop.
- **KITTI is not covered.** It needs sparse 16-bit flow, a mask of valid pixels and
  `SparseFlowAugmentor`.

## Upstream
[princeton-vl/RAFT](https://github.com/princeton-vl/RAFT/tree/2888e15a51fa41140771d3f498ed8023cff098d1) at commit `2888e15a51fa41140771d3f498ed8023cff098d1` (commit of 2025-08-24, the current head; no releases).

- The "upstream default" row runs its `FlowAugmentor`, from a copy of `augmentor.py`; the dataset and `DataLoader` are ports.
- Upstream's own machine settings: 4 workers, `pin_memory=False`, batches of 6 for Sintel. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`core/datasets.py`, line 34](https://github.com/princeton-vl/RAFT/blob/2888e15a51fa41140771d3f498ed8023cff098d1/core/datasets.py#L34-L43) |
| augmentation | [`core/utils/augmentor.py`, line 15](https://github.com/princeton-vl/RAFT/blob/2888e15a51fa41140771d3f498ed8023cff098d1/core/utils/augmentor.py#L15-L120) |
| .flo reading | [`core/utils/frame_utils.py`, line 12](https://github.com/princeton-vl/RAFT/blob/2888e15a51fa41140771d3f498ed8023cff098d1/core/utils/frame_utils.py#L12-L31) |
| `DataLoader` and stage settings | [`core/datasets.py`, line 199](https://github.com/princeton-vl/RAFT/blob/2888e15a51fa41140771d3f498ed8023cff098d1/core/datasets.py#L199-L234) |

Where our loader differs from upstream's:

- Sintel's clean and final passes alone, without the FlyingThings, KITTI and HD1K mixture of its Sintel stage
- `pin_memory=True` and persistent workers: both only make it faster
