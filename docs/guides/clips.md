# Clips

A clip does not have to come from a video file. When a video's frames are stored as image rows, such as
JPEG files with one row per frame in order, a plan of clips over runs of rows reads `T` consecutive rows as a
clip: `Plan(units=forebay.Clips(frames=T, group="episode"))` with a [`forebay.Image`](images.md) source
delivers `uint8 [B, T, 3, H, W]`, as a [`forebay.Video`](video.md) source does, with its own crops, jitter and
extra columns. Use it for datasets that ship as frames, such as 300VW, Sintel and most tracking and flow sets,
or when you need region decode.

```python
--8<-- "snippets/clips_basic.py"
```

```text
random     image (4, 8, 3, 32, 32) units [0, 1, 2, 3] first/last row [[24, 31], [69, 76], [168, 175], [208, 215]]
windowed   image (4, 8, 3, 32, 32) units [0, 1, 2, 3] first/last row [[0, 7], [8, 15], [16, 23], [24, 31]]
pairs      image (4, 2, 3, 32, 32) units [0, 1, 2, 3] first/last row [[0, 1], [1, 2], [2, 3], [3, 4]]
pairs per epoch: 252
extra      image (4, 2, 3, 32, 32) units [0, 1, 2, 3] first/last row [[27, 28], [70, 71], [172, 173], [209, 210]]
flow (4, 2, 16, 16) from the clip's first row: [0.422, 1.094, 2.688, 3.266]
box        image (4, 4, 3, 32, 32) units [0, 1, 2, 3] first/last row [[26, 29], [69, 72], [171, 174], [209, 212]]
crop of frame 0 [34.6, 35.7, 51.7, 51.7] frame 3 [34.6, 35.7, 51.7, 51.7]
```

The data are the toy episode frames from `make_toy_video.py` (see [Video](video.md)): 256 JPEG rows
indexed with `forebay.index.table`, holding the frames of four 64-frame episodes back to back.

## Runs of rows

`Clips(group=)` names the column that says which video or track each row belongs to. Each run of consecutive
rows with one value is a unit that clips are drawn from: the plan's samples are then units, not rows, and
`batch["unit"]` names them. Each unit becomes one clip of `frames` consecutive rows from a random start inside
it. In `random` above, unit 0 covers rows 0-63 and its clip is rows 24-31.

- **Crop** (`crop="box"`) crops every frame of the clip to a box, read from four numeric columns `box_x0`,
  `box_y0`, `box_x1`, `box_y1` (source pixels) on the unit's first row. Only the box is decoded.
- **Jitter** (`jitter=(scale, shift)`) moves the box per clip, as a video clip's crop jitter does. All
  frames of a clip share one crop, so `batch["crop"]` is `[B, T, 4]` with the box repeated over `T`.
- **Windows** (`cover=True`) cut every unit into back-to-back clips of `frames` rows, each a sample with a fixed
  start, as in `windowed` above. A remainder of at least half a clip gets a last clip that ends at the unit's
  end, and a unit shorter than a clip is one clip. A long unit therefore contributes `rows / frames` clips per
  epoch, and the plan reads only the frames its clips show.
- **Overlapping windows** (`tile=forebay.Tile(frames=n, stride=k)`) cut every unit into windows of `n` rows that
  start every `k` rows, and each window is a unit that a clip is drawn from. With `frames=2`,
  `Tile(frames=2, stride=1)` gives every pair of consecutive rows once per epoch, as in `pairs` above: four
  episodes of 64 rows hold 252 pairs. Without `stride=` the windows are back to back. A remainder of at least
  `min_tail` rows, half a window by default, gets a last window that ends at the unit's end, and a unit shorter
  than a window is one window.
- **Extras**: a [`forebay.Tensor`][forebay.Tensor] source beside the `Image` delivers another column per
  clip, from each clip's first row. Above, `batch["flow"]` is `float32 [B, 2, 16, 16]`. For optical flow
  with `frames=2` it is the flow of the first frame pair. The column is stored raw, shuffled and
  zstd-compressed, or FBZC; give `dtype=` and `shape=` when it records no `Kind`.
- **Extras at another row**: `forebay.Tensor("flow", rows=forebay.RowAt("flow_row"))` reads the column at the
  row that `flow_row` names on the clip's first row ([`forebay.RowAt`][forebay.RowAt]). Sintel's flow, for
  example, is stored once per pair, while its clean and final passes are both frame rows: each final-pass row
  names the clean-pass row that holds its pair's flow. Which clips exist does not change.

The rows of a unit must be consecutive in the dataset, so ingest or index frames in frame order, as the
glob in `make_toy_video.py` does. Per-frame labels are your own `.map` stage. `batch["row"]` is `[B, T]`
and `batch["crop"]` is `[B, T, 4]`, which give the source row and crop of each output frame. That is all a
stage needs to put landmarks or boxes in output pixels, with `forebay.geometric.crop_points`.

## Clips or video?

| | video (`forebay.Video`) | clips of image rows (`forebay.Image` under `Clips(group=)`) |
|---|---|---|
| storage | one compressed file per video (H.264, HEVC, AV1, ...), small | one image per frame, several times larger (intra-only) |
| random access | decodes from the keyframe before the start, so the lead-in depends on the GOP | any row, with no lead-in and one ranged read per frame |
| crop | whole frames decoded, cropped at colour conversion | only the box decoded (libjpeg-turbo region decode, DCT scaling) |
| decode engine | NVDEC, CPU or hybrid | JPEG on CPU threads, or `forebay.Image`'s GPU JPEG paths |
| without a GPU | CPU decode, conversion and resize | the decode threads crop, resize and lay out each clip (a box past the frame repeats its edge), and the extras follow the images in host memory |
| per-frame times, fps, offsets | `fps=`, `offsets=`, `tile=` | rows only: no timestamps; windows of rows with `tile=forebay.Tile(frames=, stride=)` |
| use when | the data is video, or storage matters | the data is already frames, the crops are small parts of large frames, or random access dominates |

All the numbers below come from the zoo, on the same 300VW face clips (`zoo/faces_star`: 8 clips of 8
frames of 256², batch 8, RTX 2060 SUPER, 12 threads; [zoo/README.md](../examples/faces_star.md)):

| path | clips/s |
|---|---|
| STAR's own loader (frame JPEGs, 12 workers) | 116 |
| forebay, original videos, NVDEC | 146 |
| forebay, original videos, hybrid NVDEC + CPU | 334 |
| forebay, JPEG frames as clips (box decoded only) | 1,256 |
| forebay, per-track cropped videos, primed | 1,674 |

Frames read as clips are far faster than decoding the original large frames, because each clip decodes
only the face box and has no lead-in. A video cut into small cropped files per track, each holding the
face box x 1.2 and about 13% of the source pixels, is faster still, at the price of a preprocessing step.

`zoo/landmarks_rwsa` uses `Plan(units=forebay.Rows(crop="box"))` to crop a face from a large still image: each
sample is one row, decoded inside its box, as `[B, 3, H, W]`. It reaches 10,362 samples/s (WFLW, 256² output with
98 heatmaps, batch 32, RTX 2060 SUPER). `zoo/flow_raft` does not use
clips, because its Sintel pairs are two image columns and a flow tensor column. When pairs are
consecutive rows of one sequence, `Clips(frames=2, group="sequence", tile=forebay.Tile(frames=2, stride=1))`
with `forebay.Image()` and `forebay.Tensor("flow")` is the equivalent, with every pair once per epoch.

## Limits

- A clip is `frames` consecutive rows, from a random start, back to back (`cover=True`) or in windows (`tile=`).
  There is no stride between a clip's frames, and no fps or offsets, because image rows have no times. Clips
  never cross a unit's rows.
- The batch keys of clips of image rows differ from a video's. The clip is `image`, not `video`, and there is
  no `start` or `frame`. `label` has `B * T` entries, the dataset's per-row label of every frame.
