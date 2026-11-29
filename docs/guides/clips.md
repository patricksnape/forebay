# Clips

A clip does not have to come from a video file. If a video's frames are stored as image rows (JPEG
files, one row per frame, in order), the [image lane](images.md) can read `T` consecutive rows as a
clip: `.image(clips=forebay.Clips(frames, units))` delivers `uint8 [B, T, 3, H, W]` like the
[video lane](video.md), with its own crops, jitter and extra columns. Use it for datasets that ship as
frames (300VW, Sintel, most tracking and flow sets), or when you need region decode.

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

The data here are the toy episode frames from `make_toy_video.py` (see [Video](video.md)): 256 JPEG
rows indexed with `index_table`, the frames of four 64-frame episodes back to back.

## Units

[`forebay.ClipUnits`][forebay.ClipUnits] are columns, one entry per unit: its `first` row, its number of
`rows`, its crop `box` `(x0, y0, x1, y1)` in source pixels, and optionally `extra_row`. The plan's
items are then units, not rows (`batch["unit"]`). Each unit becomes one clip of `frames` consecutive
rows from a random start inside it (`random` above: rows 45-52 of unit 0's rows 0-63); the box crops
every frame of the clip and only the box is decoded.

- **`jitter=(size, shift)`** moves the box per clip, as `.video(crop_jitter=)`. All frames of a clip
  share one crop (`batch["crop"]` is `[B, T, 4]`, repeated over `T`).
- **`window_stride=s`** splits every unit into windows of `T` rows every `s` rows
  (`window_stride=frames`: back to back, `windowed` above) and makes each window a unit with a fixed
  start. A remainder of at least `T / 2` rows gets a last window ending at the unit's end; a unit shorter
  than `T` is one window. So a long unit contributes `len / stride` clips per epoch, and a window plan
  reads only the frames its clips show (overlapping windows share their rows). `Clips.windowed()` shows
  the resulting units (`window_of` says each window's parent).
- **`extra=forebay.ClipExtra(blob, dtype, shape, codec)`** delivers another blob column per clip, from
  `units.extra_row` or from each clip's first row: `batch["flow"]` is `float32 [B, 2, 16, 16]` above. For
  optical flow with `frames=2` it is the flow of the first frame pair. Codecs `RAW`, `SHUFFLE_ZSTD`
  or `FBZC`.

The rows of a unit must be consecutive in the dataset (ingest or index frames in frame order, as the
glob in `make_toy_video.py` does). Per-frame labels are your own `.map` stage: `batch["row"]` is
`[B, T]` and `batch["crop"]` `[B, T, 4]` give the source row and crop of each output frame, which is all
a stage needs to put landmarks or boxes in output pixels (`forebay.geometric.crop_points`).

## Clips or video?

| | video (`.video`) | clips (`.image(clips=)`) |
|---|---|---|
| storage | one H.264 / HEVC / AV1 file per video, small | one image per frame, several times larger (intra-only) |
| random access | decode from the keyframe before the start: lead-in depends on the GOP | any row: no lead-in, one ranged read per frame |
| crop | whole frames decoded, crop at colour conversion | only the box decoded (libjpeg-turbo region decode, DCT scaling) |
| decode engine | NVDEC / CPU / hybrid | JPEG on CPU threads or the GPU JPEG paths of the image lane |
| without a GPU | CPU decode, convert and resize | the decode threads crop, resize and lay out each clip (box past the frame: its edge repeats), the extras follow the images in host memory |
| per-frame times, fps, offsets | `fps=`, `offsets=`, `Segments` | rows only: no timestamps, `stride` is not a parameter |
| use when | the data is video, or storage matters | the data is frames already, small crops of large frames, random access dominates |

Numbers from the zoo, all on the same 300VW face clips (`zoo/faces_star`, 8 clips of 8 frames of 256²,
batch 8, RTX 2060 SUPER, 12 threads; [zoo/README.md](../examples/faces_star.md)):

| path | clips/s |
|---|---|
| STAR's own loader (frame JPEGs, 12 workers) | 116 |
| forebay, original videos, NVDEC | 146 |
| forebay, original videos, hybrid NVDEC + CPU | 334 |
| forebay, JPEG frames as clips (box decoded only) | 1,256 |
| forebay, per-track cropped videos, baked | 1,674 |

So frames-as-clips are far ahead of decoding the original large frames: each clip decodes only the face
box and has no lead-in. A video cut into small per-track cropped files (the face box x 1.2, about 13% of
the source pixels) is faster still, at the price of a preprocessing step. `zoo/landmarks_rwsa` uses
`Clips(1, units)`: one-frame clips as a way to crop a face from a large still image: 10,362 samples/s
(WFLW, 256² output with 98 heatmaps, batch 32). `zoo/flow_raft` does not use clips: Sintel pairs are
two image columns and a flow tensor column; `Clips(2, units, extra=ClipExtra("flow", ...))` is the
equivalent when pairs are consecutive rows of one sequence.

## Limits

- A clip is `frames` consecutive rows: there is no `stride`, `fps` or `offsets` (times do not exist for
  image rows), and clips never cross a unit's rows.
- The clip lane's batch keys differ from the video lane's (`image`, not `video`; no `start`, `frame`)
  and `label` has `B * T` entries (the dataset's per-row label of every frame).
