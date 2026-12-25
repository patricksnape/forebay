# Clips

Suppose you have a directory of JPEGs for each episode of a recording.
To read eight frames at a time, index the frames in order and give each
row an episode ID. [`forebay.Clips`][forebay.Clips] picks the rows and
[`forebay.Image`](images.md) reads them. A clip stays within one episode.

For a collection of MP4 files, see [Video](video.md). The examples below
use the JPEGs from the [video setup](video.md#the-smallest-pipeline).
Run the setup first. It creates `data/clipds` with four episodes of 64
frames each. The examples use PyTorch on the CPU.

## Runs of rows

A **run** is a group of consecutive rows with the same value in a column.
Here `group="episode"` gives four runs. If an episode ID occurs again
after a different ID, it starts a new run. Sort by episode and frame
number before indexing.

### Take one clip per episode

The helper below reads the first batch and prints its shape and the first
and last row numbers of each clip. Turning off shuffling keeps the episodes
in order. The plan still chooses a random starting frame within each episode.

```python
--8<-- "snippets/clips_basic.py:random"
```

```text
random (4, 8, 3, 32, 32) [[24, 31], [69, 76], [168, 175], [208, 215]]
```

The first episode occupies rows 0 through 63. Its clip starts at row 24
and ends at row 31. The shape tells you that the batch holds four clips,
each with eight RGB frames of 32 × 32 pixels.

### Read successive clips

Set `at=forebay.Grid()` to split each episode into eight-frame clips. Compare
the first batch with the one above.

```python
--8<-- "snippets/clips_basic.py:windows"
```

```text
windowed (4, 8, 3, 32, 32) [[0, 7], [8, 15], [16, 23], [24, 31]]
```

All four clips now come from the first episode. Each episode contributes
eight clips per epoch. If at least half a clip remains at the end of a
run, Forebay takes a final clip ending on the last row. It can overlap
the previous clip. A run shorter than one clip contributes one clip.

### Read every adjacent pair

For optical flow you often need frames 0 and 1, then 1 and 2, and so on.
Use a two-frame window and move its start by one row each time.

```python
--8<-- "snippets/clips_basic.py:pairs"
```

```text
pairs (4, 2, 3, 32, 32) [[0, 1], [1, 2], [2, 3], [3, 4]]
pairs per epoch: 252
```

Each of the four episodes has 63 pairs. Rows 63 and 64 belong to
different episodes, so they never form a pair.

[`Tile`][forebay.Tile] controls the distance between window starts.
By default windows are back to back. Set `min_tail` to control how
many leftover rows qualify for a final window. The default is half
a window. If the window is longer than the clip, the plan chooses a
start within it.

### Read the flow for a pair

The example index stores a small array called `flow` on each frame row.
For a pair starting on row 27, you need the array on row 27. Add a
[`Tensor`](tensors.md) source to read the first row of each clip.
Here the plan picks one pair per episode.

```python
--8<-- "snippets/clips_basic.py:extras"
```

```text
extra (4, 2, 3, 32, 32) [[27, 28], [70, 71], [172, 173], [209, 210]]
flow (4, 2, 16, 16) from the clip's first row: [0.422, 1.094, 2.688, 3.266]
```

The flow array has two components per pixel and one entry per clip.
To share the same flow between different renderings of a sequence, store
the row number that holds the flow in a column called `flow_row`. Use
`forebay.Tensor("flow", rows=forebay.RowAt("flow_row"))` to follow it.
For pairs stored in two image columns, see the [RAFT example](../examples/flow_raft.md).

### Keep the crop steady

Open the transforms with [`forebay.CropBox("centre")`][forebay.CropBox] to
select a rectangle in source pixels. The index records its corners in
`centre_x0`, `centre_y0`, `centre_x1` and `centre_y1`.

```python
--8<-- "snippets/clips_basic.py:crop"
```

```text
box (4, 4, 3, 32, 32) [[26, 29], [69, 72], [171, 174], [209, 212]]
crop of frame 0 [34.6, 35.7, 51.7, 51.7] frame 3 [34.6, 35.7, 51.7, 51.7]
```

`jitter=(scale, shift)` varies the crop once per clip. The first and last
frames use the same rectangle, so the crop stays steady as the subject
moves. To align landmarks with the output, use `batch["row"]` to look up
each frame's points and `batch["crop"]` with `forebay.geometric.crop_points`
to transform them.

## Clips or video?

| What matters for your data | Image rows with `forebay.Image` | Video files with `forebay.Video` |
|---|---|---|
| Storage | One image per frame | Video compression usually saves space. |
| Random access | Start at any row. JPEG region decoding can read a small crop. | Decoding may have to start at an earlier keyframe. |
| Timing | Frame order comes from the rows. | Select frames by time, frame rate or offset. |
| Decoding | CPU or GPU JPEG decoding | CPU, NVDEC or a combination of the two |

The [face tracking example](../examples/faces_star.md) crops
a small face out of a large frame. JPEGs let the decoder skip much of
the background. If you can prepare the data in advance, another option
is to [prime](../concepts/priming.md) a cropped video for each track.

<details markdown="1">
<summary>Compare read speeds on 300VW</summary>

These measurements used an RTX 2060 SUPER with 12 CPU threads. Each
batch contained eight clips of eight frames at 256 × 256 pixels.

| Input and decoder | Clips/s |
|---|---:|
| STAR loader, JPEG frames, 12 workers | 116 |
| Original videos, NVDEC | 146 |
| Original videos, NVDEC and CPU | 334 |
| JPEG frames, face region only | 1,256 |
| Primed videos cropped to each track | 1,674 |

</details>

For a single face in a still image, use `forebay.CropBox("box")` with the
default units, as in the [facial landmarks example](../examples/landmarks_rwsa.md).

## Limits

Frames within a clip are consecutive. The stride in `Tile` moves the whole
window. For a time interval between individual frames, use [video files](video.md).

Image clips arrive in `batch["image"]`. For a batch of `B` clips of `T`
frames, `batch["row"]` has shape `(B, T)` and `batch["crop"]` has shape
`(B, T, 4)`. Use `batch["unit"]` to identify the run or window. There
are no video timestamps or `frame` entries in this batch.
