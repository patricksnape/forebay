# Clips

A clip does not have to come from a video file. When a video's frames are stored as image rows, such as
JPEG files with one row per frame in order, the [image lane](images.md) can read `T` consecutive rows as a
clip. `.image(clips=forebay.Clips(frames, units))` delivers `uint8 [B, T, 3, H, W]`, as the
[video lane](video.md) does, with its own crops, jitter and extra columns. Use it for datasets that ship
as frames, such as 300VW, Sintel and most tracking and flow sets, or when you need region decode.

```python
--8<-- "snippets/clips_basic.py"
```

```text
random     image (4, 8, 3, 32, 32) units [0, 1, 2, 3] first/last row [[45, 52], [98, 105], [176, 183], [200, 207]]
windowed   image (4, 8, 3, 32, 32) units [0, 1, 2, 3] first/last row [[0, 7], [8, 15], [16, 23], [24, 31]]
extra      image (4, 2, 3, 32, 32) units [0, 1, 2, 3] first/last row [[49, 50], [101, 102], [181, 182], [201, 202]]
flow (4, 2, 16, 16) from the clip's first row: [0.766, 1.578, 2.828, 3.141]
box        image (4, 4, 3, 32, 32) units [0, 0, 0, 0] first/last row [[48, 51], [36, 39], [51, 54], [9, 12]]
crop of frame 0 [38.5, 32.7, 56.1, 56.1] frame 3 [38.5, 32.7, 56.1, 56.1]
```

The data are the toy episode frames from `make_toy_video.py` (see [Video](video.md)): 256 JPEG rows
indexed with `index_table`, holding the frames of four 64-frame episodes back to back.

## Units

[`forebay.ClipUnits`][forebay.ClipUnits] holds columns with one entry per unit: the unit's `first` row, its
number of `rows`, its crop `box` `(x0, y0, x1, y1)` in source pixels, and optionally an `extra_row`. The
plan's items are then units, not rows, and `batch["unit"]` names them. Each unit becomes one clip of
`frames` consecutive rows from a random start inside it. In `random` above, unit 0 covers rows 0-63 and
its clip is rows 45-52. The box crops every frame of the clip, and only the box is decoded.

- **Jitter** (`jitter=(size, shift)`) moves the box per clip, as the video lane's crop jitter does. All
  frames of a clip share one crop, so `batch["crop"]` is `[B, T, 4]` with the box repeated over `T`.
- **Windows** (`window_stride=s`) split every unit into windows of `T` rows every `s` rows, and make each
  window a unit with a fixed start. A stride equal to `frames` gives back-to-back windows, as in
  `windowed` above. A remainder of at least `T / 2` rows gets a last window that ends at the unit's end,
  and a unit shorter than `T` is one window. A long unit therefore contributes `len / stride` clips per
  epoch, and a window plan reads only the frames its clips show, with overlapping windows sharing their
  rows. `Clips.windowed()` shows the resulting units, and its `window_of` says which unit each window
  came from.
- **Extras** (`extra=forebay.ClipExtra(blob, dtype, shape, codec)`) deliver another blob column per clip,
  from `units.extra_row` or from each clip's first row. Above, `batch["flow"]` is `float32 [B, 2, 16, 16]`.
  For optical flow with `frames=2` it is the flow of the first frame pair. The codec is `RAW`,
  `SHUFFLE_ZSTD` or `FBZC`.

The rows of a unit must be consecutive in the dataset, so ingest or index frames in frame order, as the
glob in `make_toy_video.py` does. Per-frame labels are your own `.map` stage. `batch["row"]` is `[B, T]`
and `batch["crop"]` is `[B, T, 4]`, which give the source row and crop of each output frame. That is all a
stage needs to put landmarks or boxes in output pixels, with `forebay.geometric.crop_points`.

## Clips or video?

| | video (`.video`) | clips (`.image(clips=)`) |
|---|---|---|
| storage | one compressed file per video (H.264, HEVC, AV1, ...), small | one image per frame, several times larger (intra-only) |
| random access | decodes from the keyframe before the start, so the lead-in depends on the GOP | any row, with no lead-in and one ranged read per frame |
| crop | whole frames decoded, cropped at colour conversion | only the box decoded (libjpeg-turbo region decode, DCT scaling) |
| decode engine | NVDEC, CPU or hybrid | JPEG on CPU threads, or the image lane's GPU JPEG paths |
| without a GPU | CPU decode, conversion and resize | the decode threads crop, resize and lay out each clip (a box past the frame repeats its edge), and the extras follow the images in host memory |
| per-frame times, fps, offsets | `fps=`, `offsets=`, `Segments` | rows only: no timestamps, and `stride` is not a parameter |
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

`zoo/landmarks_rwsa` uses `Clips(1, units)`, one-frame clips, to crop a face from a large still image. It
reaches 10,362 samples/s (WFLW, 256² output with 98 heatmaps, batch 32). `zoo/flow_raft` does not use
clips, because its Sintel pairs are two image columns and a flow tensor column. When pairs are
consecutive rows of one sequence, `Clips(2, units, extra=ClipExtra("flow", ...))` is the equivalent.

## Limits

- A clip is `frames` consecutive rows. There is no stride, fps or offsets, because image rows have no
  times, and clips never cross a unit's rows.
- The clip lane's batch keys differ from the video lane's. The clip is `image`, not `video`, and there is
  no `start` or `frame`. `label` has `B * T` entries, the dataset's per-row label of every frame.
