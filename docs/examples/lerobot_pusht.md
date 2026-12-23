# Robotics: LeRobot v3 (pusht, diffusion-policy deltas)

## What the canonical loader does
`reference.py` ports the `huggingface/lerobot` datasets. `delta_timestamps` become delta indices `round(s x fps)`. The query rows are `anchor + delta`, clamped to the episode's rows, with a `{key}_is_pad` flag. Video frames are decoded at the queried rows' timestamps plus the episode's `from_timestamp`, because all 206 episodes live in one AV1 mp4. The deltas are (-0.1, 0) s for image and state, and (-0.1 ... 1.4) s for action (16 steps).

## The forebay pipeline
forebay reads the dataset as it is. `forebay.index.files(DIR, [the mp4], column="media")` writes a sidecar media index under `DIR` and leaves the video untouched ([`forebay.index.files`][forebay.index.files]).

```python
--8<-- "zoo/lerobot_pusht/forebay_loader.py"
```

- The dataset has one row per frame. `Plan(units=forebay.Clips(frames=2, offsets=(-0.1, 0.0), at="timestamp", clamp="episode_index"))` makes one clip per row, anchored at its time in the episode's video. Each clip is clamped to its episode, so offset frames before the start or after the end repeat the edge frame, as LeRobot pads.
- [`forebay.Video`][forebay.Video] decodes the frames at offsets of -0.1 s and 0 s from each anchor. AV1 decodes on the CPU with libdav1d.
- [`forebay.Fields`][forebay.Fields] with [`forebay.RowOffsets`][forebay.RowOffsets] reads the state and action columns at the delta rows. They are clamped to the episode and flagged in `batch[forebay.keys.is_pad_of(column)]`.
- For several cameras, add one `forebay.Video("cam_a", name="cam_a")` source per camera to the same pipeline. The cameras share samples, starts and draws, and each arrives under its name, as `batch["cam_a"]`.

## Checked against the canonical loader
`python zoo/lerobot_pusht/check.py PUSHT INDEX_DIR` runs the check on 25,650 frames.

| | result |
|---|---|
| every frame an anchor once per epoch | yes |
| state / action rows and values == LeRobot's | yes |
| `*_is_pad` == LeRobot's | yes |
| image deltas padded at episode starts as LeRobot | yes (13 samples in 31 batches) |
| video frames vs LeRobot's (PyAV decode of the mp4) | 0.36 uint8 levels mean |
| two cameras (video columns) in one pipeline, synchronised | yes |

## Throughput
The workload is pusht with 2 x 96^2 frames, state and 16-step actions, at batch 64. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| LeRobot __getitem__ path, ported (workers 8) | 828/s |  | 1.2 GB | 0.0 GB | 1.15 s |
| forebay (AV1 in place, CPU decode, offsets) | 20,482/s | x24.7 | 0.3 GB | 0.0 GB | 0.12 s |
| forebay tuned | 24,356/s | x29.4 | 0.0 GB | 0.0 GB | 0.07 s |

The loader is CPU-bound on AV1 decode with libdav1d.

## Caveats
- GPU AV1 decode needs a GPU whose NVDEC decodes AV1, such as an RTX 30 or 40 series card, an A10 or an L4. On the others, the A100 and H100 included, AV1 decodes on the CPU.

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
