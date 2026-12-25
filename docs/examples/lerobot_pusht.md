# Align robot observations and actions { #robotics-lerobot-v3-pusht-diffusion-policy-deltas }

A policy for a robot arm might look at the last two camera frames and predict the next
second or so of movement. One training sample then needs video frames, states and actions
from different moments of the same episode. This example assembles them from a LeRobot v3
dataset, `pusht`, with the time offsets that diffusion policy uses.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` ports the datasets of `huggingface/lerobot`. You list the moments you want
in `delta_timestamps`, in seconds from an *anchor* frame.

| Data | Offsets from the anchor |
|---|---|
| image and state | -0.1 s and 0 s |
| action | 16 steps from -0.1 s to 1.4 s |

LeRobot turns each offset into a number of rows, `round(s x fps)`, and adds it to the
anchor's row. Rows before the start or after the end of the episode are replaced by the
nearest row inside it, and `{key}_is_pad` marks them.

The video frames are decoded at the timestamps of those rows. All 206 episodes share one
AV1 file, so LeRobot adds the episode's `from_timestamp` first.

## The Forebay pipeline

The `index` function writes a Forebay dataset with one row per frame, using
[`forebay.index.table`][forebay.index.table]. A row holds the episode, the frame's number
in the episode, its time in the shared video, its state and its action. Every row names
the same MP4, which stays where it is. Forebay writes an index of the video next to the
dataset.

```python
--8<-- "zoo/lerobot_pusht/forebay_loader.py"
```

**The frames.** The plan makes one clip per row, with `offsets=(-0.1, 0.0)`.
`at=forebay.RowTime("video_time", clamp="episode")` anchors the clip at the row's time in
the video and keeps it inside the episode, so a frame before the start repeats the first one, as LeRobot pads.
[`forebay.Video`][forebay.Video] decodes the frames. AV1 decodes on the CPU here, with
libdav1d.

**The states and actions.** [`forebay.Fields`][forebay.Fields] with
[`forebay.RowOffsets`][forebay.RowOffsets] reads each column at the neighbouring rows of
the same episode. `batch[forebay.keys.is_pad_of(column)]` marks the rows that were
repeated.

**Several cameras.** `pusht` has one camera. For more, add one source for each, such as
`forebay.Video("cam_a", name="cam_a")`. The cameras share the plan, so they show the same
samples at the same times with the same random draws. Each arrives under its own name,
such as `batch["cam_a"]`.

## Checked against the original loader { #checked-against-the-canonical-loader }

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

The workload is `pusht` with two frames of 96 x 96, the states and 16 steps of action, in
batches of 64. Rates are samples per second in steady state, each the median of
alternating runs. The machine had an A100-SXM4-80GB, 16 CPU cores and 64 GiB of RAM
(Modal), and the data was in the page cache. "Tuned" uses the settings that
[`tune`][forebay.tune] measured on this machine. [Performance](../performance/index.md)
describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| LeRobot __getitem__ path, ported (workers 8) | 828/s |  | 1.2 GB | 0.0 GB | 1.15 s |
| Forebay (AV1 in place, CPU decode, offsets) | 20,482/s | x24.7 | 0.3 GB | 0.0 GB | 0.12 s |
| Forebay tuned | 24,356/s | x29.4 | 0.0 GB | 0.0 GB | 0.07 s |

The ratios here are too high. The original loader's rate comes from a port that is slower
than the one in `reference.py`, which runs 3.3 times as fast on a desktop.

Decoding AV1 on the CPU with libdav1d is the limit.

## Caveats

To decode AV1 on the GPU, you need one whose NVDEC supports it, such as an RTX 30 or 40
series card, an A10 or an L4. On others, including the A100 and H100, AV1 decodes on the
CPU.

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
