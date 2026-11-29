# Robotics: LeRobot v3 (pusht, diffusion-policy deltas)

## What the canonical loader does
`huggingface/lerobot` datasets (ported in `reference.py`): `delta_timestamps` become delta indices `round(s x fps)`; the query rows are `anchor + delta`, clamped to the episode's rows, with a `{key}_is_pad` flag; video frames are decoded at the queried rows' timestamps plus the episode's `from_timestamp` (all 206 episodes live in one AV1 mp4). Deltas: image and state (-0.1, 0) s, action (-0.1 ... 1.4) s (16 steps).

## The forebay pipeline
forebay reads the dataset as it is. `forebay.index.files(DIR, [the mp4], column="media")` writes a sidecar media index under `DIR`; the video itself is untouched ([`forebay.index.files`][forebay.index.files]).

```python
--8<-- "zoo/lerobot_pusht/forebay_loader.py"
```

- [`forebay.UnitTable`][forebay.UnitTable]: one unit per frame, anchored at its episode-video time. `clamp=` is the episode's time span, so offset frames before the start or after the end repeat the edge frame, as LeRobot pads.
- [`Pipeline.video`][forebay.Pipeline.video] with `offsets=(-0.1, 0)` decodes the frames at those offsets from each anchor. AV1 decodes on the CPU (libdav1d, `decode=forebay.VideoDecode.CPU`).
- [`Pipeline.offsets`][forebay.Pipeline.offsets] gathers the state and action rows from the parquet table at the delta rows, clamped to the episode (`groups=`) and with `*_is_pad`.
- Several cameras: one `.video(column="cam_a")` per camera in the same pipeline share units, starts and draws, and arrive as `batch[camera]`.

## Checked against the canonical loader
`python zoo/lerobot_pusht/check.py PUSHT INDEX_DIR` (25,650 frames).

| | result |
|---|---|
| every frame an anchor once per epoch | yes |
| state / action rows and values == LeRobot's | yes |
| `*_is_pad` == LeRobot's | yes |
| image deltas padded at episode starts as LeRobot | yes (13 samples in 31 batches) |
| video frames vs LeRobot's (PyAV decode of the mp4) | 0.36 uint8 levels mean |
| two cameras (video columns) in one pipeline, synchronised | yes |

## Throughput
pusht, 2 x 96^2 frames + state + 16-step actions, batch 64. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (LeRobot `__getitem__` path ported: PyAV seek + decode per sample, 8 workers) | as-is | tuned |
|---|---|---|
| 950/s | 29,092/s (x30.6; AV1 in place, CPU decode) | 29,021/s ([`tune`][forebay.tune] keeps the defaults) |

CPU-bound on AV1 decode (libdav1d).

## Caveats
- GPU AV1 decode needs a GPU with NVDEC AV1 (Ampere or newer). On older GPUs, such as the Turing card used here, AV1 decodes on the CPU.
