# Optical flow: RAFT FlowAugmentor (photometric part)

Canonical (princeton-vl/RAFT core/utils/augmentor.py, ported draws in reference.py):
color_transform (with p 0.2 each frame gets its own ColorJitter(0.4, 0.4, 0.4, 0.5/3.14) draw, else
one draw on the stacked pair) and eraser_transform (p 0.5: 1-2 boxes, sides 50-99, on img2, filled
with img2's mean colour). The spatial part (scale + stretch + crop + flips) is forebay.geometric,
checked in bench/spec/check_sintel.py.

forebay: the flow read as `forebay.Tensor("flow", role=forebay.Role.VECTOR_FIELD, belongs_to="img1")`, then
`.transform(RandomScaleCrop, HFlip, VFlip, ColorJitter(..., asymmetric=0.2), Occlude(p=0.5, count=(1, 2),
size=(50, 100), columns=("img2",)), columns=("img1", "img2"))`.

Check (`python zoo/flow_raft/check.py SINTEL_VIEW SINTEL_ROOT`):
| | RAFT | forebay |
|---|---|---|
| asymmetric share | 0.201 | 0.199 |
| eraser applied | 0.502 | 0.503 |
| two boxes per erasure | 0.494 | 0.502 |
| mean box side | 74.6 | 74.6 |
| Sintel batches: symmetric = same jitter, boxes only in img2 with one colour, img1 untouched | | yes |

Gaps found:
- FIXED (gap D, independent per-column draws): `ColorJitter(asymmetric=p)` gives columns after the
  first their own draws with probability p; `Occlude(..., columns=)` applies to chosen columns.
- OPEN (small): in symmetric samples RAFT jitters the stacked pair, so contrast uses the pair's mean;
  forebay applies the same factors per frame (per-frame mean).
- OPEN (small): RAFT erases before the spatial transform (boxes in source pixels, then scaled);
  forebay after the crop.
- OPEN: KITTI sparse 16-bit flow + valid mask (SparseFlowAugmentor); no KITTI data here.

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
