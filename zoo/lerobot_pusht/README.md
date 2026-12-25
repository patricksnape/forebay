# Robotics: LeRobot v3.0 (pusht, diffusion-policy delta_timestamps)

## Original loader

huggingface/lerobot's datasets, ported in `reference.py`. Delta indices round(s x fps);
query rows anchor + delta clamped to the episode's rows with {key}_is_pad; video frames at the
queried rows' timestamps + the episode's from_timestamp (all 206 episodes are one AV1 mp4).
Deltas: image / state (-0.1, 0) s, action (-0.1 .. 1.4) s (16).

## Forebay pipeline

The dataset is read in place. `forebay_loader.index(PUSHT, DIR)` indexes LeRobot's frame table, one row per
frame (`episode`, `frame_index`, `video_time` = the episode's from_timestamp + timestamp, `observation.state`,
`action`), every row naming the one mp4 (`forebay.index.table(..., file_columns={"media": forebay.index.File()})`: a
sidecar media index under DIR, the video untouched). `forebay.Plan(units=forebay.Clips(frames=2, offsets=(-0.1, 0),
at=forebay.RowTime("video_time", clamp="episode")))` anchors one clip per frame, clamped to its episode;
`forebay.Video(decode=forebay.VideoDecode.CPU)` (AV1 via libdav1d), `forebay.Fields("observation.state",
rows=forebay.RowOffsets((-1, 0), group="episode", order="frame_index"))` and `forebay.Fields("action",
rows=forebay.RowOffsets((-1 .. 14), group="episode", order="frame_index"))`.

## Check

`python zoo/lerobot_pusht/check.py PUSHT INDEX_DIR`, 25,650 frames:

| | result |
|---|---|
| every frame an anchor once per epoch | yes |
| state / action rows and values == LeRobot's | yes |
| *_is_pad == LeRobot's | yes |
| image deltas padded at episode starts as LeRobot | yes (13 samples in 31 batches) |
| video frames vs LeRobot's frames (PyAV decode of the mp4) | 0.36 uint8 levels mean |
| two cameras (video columns) in one pipeline, synchronised | yes |

## Throughput

`python zoo/lerobot_pusht/bench.py PUSHT_ROOT INDEX_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- LeRobot v3 stores AV1 by default. NVDEC decodes it only on GPUs whose NVDEC supports AV1 (not Turing, the A100 or the
  H100); others decode it on the CPU with libdav1d.
- Several cameras go in one pipeline as `forebay.Video("cam_a", name="cam_a")`, `forebay.Video("cam_b", name="cam_b")`:
  one plan gives every camera the same clips, starts and draws. Their batches are `batch[name]` and
  `batch[forebay.keys.camera_key(name, "frame")]`.
- `forebay.index.table` indexes every video file column in place, in `<column>_index` sidecars.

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
