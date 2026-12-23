# Robotics: LeRobot v3.0 (pusht, diffusion-policy delta_timestamps)

Canonical (huggingface/lerobot datasets, ported in reference.py): delta indices round(s x fps);
query rows anchor + delta clamped to the episode's rows with {key}_is_pad; video frames at the
queried rows' timestamps + the episode's from_timestamp (all 206 episodes are one AV1 mp4).
Deltas: image / state (-0.1, 0) s, action (-0.1 .. 1.4) s (16).

forebay, on the dataset in place: `forebay_loader.index(PUSHT, DIR)` indexes LeRobot's frame table, one row per
frame (`episode`, `frame_index`, `video_time` = the episode's from_timestamp + timestamp, `observation.state`,
`action`), every row naming the one mp4 (`forebay.index.table(..., file_columns={"media": forebay.index.File()})`: a
sidecar media index under DIR, the video untouched). `forebay.Plan(units=forebay.Clips(frames=2, offsets=(-0.1, 0),
at="video_time", clamp="episode"))` anchors one clip per frame, clamped to its episode;
`forebay.Video(decode=forebay.VideoDecode.CPU)` (AV1 via libdav1d), `forebay.Fields("observation.state",
rows=forebay.RowOffsets((-1, 0), group="episode", order="frame_index"))` and `forebay.Fields("action",
rows=forebay.RowOffsets((-1 .. 14), group="episode", order="frame_index"))`.

Check (`python zoo/lerobot_pusht/check.py PUSHT INDEX_DIR`, 25,650 frames):
| | result |
|---|---|
| every frame an anchor once per epoch | yes |
| state / action rows and values == LeRobot's | yes |
| *_is_pad == LeRobot's | yes |
| image deltas padded at episode starts as LeRobot | yes (13 samples in 31 batches) |
| video frames vs LeRobot's frames (PyAV decode of the mp4) | 0.36 uint8 levels mean |
| two cameras (video columns) in one pipeline, synchronised | yes |

Gaps found:
- FIXED: AV1 video (LeRobot v3's default codec): CPU decode via libdav1d (av1C extradata), NVDEC
  mapping for GPUs whose NVDEC decodes AV1.
- FIXED: videos indexed in place by forebay.index.files (sidecar media indexes, planner columns).
- FIXED (gap B): neighbour rows for non-video keys (`forebay.RowOffsets`, in logical episode order,
  clamped to the episode, *_is_pad); offset video frames clamped to the episode (`Clips(clamp=)`: episodes
  inside one video).
- FIXED (gap C): several video columns per pipeline (`forebay.Video("cam_a", name="cam_a")`,
  `forebay.Video("cam_b", name="cam_b")`, one plan: same clips / starts / draws per camera; batch[name],
  batch[forebay.keys.camera_key(name, "frame")]);
  forebay.index.table indexes every video file column in place (`<column>_index` sidecars).
- GPU AV1 decode needs a GPU whose NVDEC decodes AV1 (not Turing, the A100 or the H100); others decode it on the CPU.
- Memory (fixed 2026-11-27): the engine added +0.7 GB (+3.9 GB at lookahead 32), which was not the
  read arena: the clips planned at once each parsed their own copy of the video's media index (one
  pusht row, ~1 MB parsed, ~2,000 in flight at lookahead 16), and each clip re-sorted the video's
  25,650-frame timeline six times (also the throughput limit: 2.7k clips/s). Indexes now load once
  per media (single flight) with a cached per-video timeline: +0.0 GB, 29k clips/s.

## Upstream
[huggingface/lerobot](https://github.com/huggingface/lerobot/tree/b07adcc5e3ce42c26a248236dbb3571f84c28c43) at commit `b07adcc5e3ce42c26a248236dbb3571f84c28c43` (a commit of the main branch after v0.7.1).

- The "upstream default" row runs a port of its window and decode steps: the package needs its own environment.
- Upstream's own machine settings: 4 workers, `prefetch_factor` 4, persistent. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| a batch's items | [`src/lerobot/datasets/dataset_reader.py`, line 480](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/datasets/dataset_reader.py#L480-L531) |
| window rows and padding | [`src/lerobot/datasets/dataset_reader.py`, line 298](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/datasets/dataset_reader.py#L298-L311) |
| decode backend choice | [`src/lerobot/datasets/video_utils.py`, line 121](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/datasets/video_utils.py#L121-L169) |
| torchcodec decode, cached decoders | [`src/lerobot/datasets/video_utils.py`, line 415](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/datasets/video_utils.py#L415-L477) |
| torchcodec dependency by platform | [`pyproject.toml`, line 123](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/pyproject.toml#L123-L125) |
| `DataLoader` | [`src/lerobot/scripts/lerobot_train.py`, line 453](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/scripts/lerobot_train.py#L453-L478) |
| float conversion on the GPU | [`src/lerobot/scripts/lerobot_train.py`, line 176](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/scripts/lerobot_train.py#L176) |
| workers and prefetch | [`src/lerobot/configs/train.py`, line 148](https://github.com/huggingface/lerobot/blob/b07adcc5e3ce42c26a248236dbb3571f84c28c43/src/lerobot/configs/train.py#L148-L151) |

Where our loader differs from upstream's:

- video decoding is torchcodec with cached decoders and approximate seeks: LeRobot's default where torchcodec has wheels (x86-64 and ARM Linux, Apple silicon, Windows), and what runs here; elsewhere it falls back to PyAV
- the table is read into NumPy arrays, where LeRobot reads each batch from a Hugging Face dataset: faster than upstream
