# Action-conditioned world-model episodes (NWM / Cosmos pattern)

## Original loader

Models sampling context frames plus a future goal frame from H.264 episode videos alongside a clamped action chunk and current ego state (1 row per frame). `reference.py` decodes frames via PyAV and indexes actions/states in Python; `reference_optimized.py` optimizes PyAV decoding and batch collation.

## Forebay pipeline

`forebay.Plan` with `forebay.Clips(frames=len(FRAME_OFFSETS), offsets=FRAME_OFFSETS, at=forebay.RowTime("video_time", clamp="episode"))`, `forebay.Video("media")`, `forebay.Fields("action", rows=forebay.RowOffsets(ACTION_DELTAS, group="episode", order="frame_index"))`, and `forebay.Fields("state")`, followed by `forebay.Resize((256, 256))`.

## Data

    python zoo/wm_action_video/prepare.py OUT_DIR [--episodes 16] [--ep-len 64] [--size 256]

Generates 16 synthetic H.264 MP4 episodes (64 frames, 256×256, 10 fps, `libx264 -g 8 -crf 23 -preset ultrafast`) plus per-frame `state` and `action` arrays (`actions.npz` and indexed table at `OUT_DIR/index`).

## Check

`python zoo/wm_action_video/check.py OUT_DIR`:

| | result |
|---|---|
| `video` | `(16, 5, 3, 256, 256)` `uint8` |
| `action` | `(16, 8, 4)` `float32`, exact match with episode-clamped `ACTION_DELTAS` |
| `state` | `(16, 4)` `float32` (flat + `state_offsets` with `state_len == 4`), exact match |
| failures | 0 |

## Throughput

`bench.py OUT_DIR`; Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `B=16`, `ZOO_QUICK=1`, warm cache:

| | samples/s | RAM / VRAM | first batch |
|---|---:|---:|---:|
| upstream default | 290 | 1.8 / 0.2 GB | 1.20 s |
| optimized torch | 509 | 1.5 / 0.2 GB | 0.90 s |
| forebay default | 4,989 | 1.2 / 0.8 GB | 0.28 s |
| forebay tuned (`video.cpu_decoders=10`) | **5,976** (×20.63 vs up / ×11.73 vs opt) | — | — |
| forebay primed (`-bf 0`, `veryfast`, `budget=1.3`) | 2,832 | — | — |
| forebay primed (`source` kept verbatim, `budget=3.0`) | 4,871 | — | — |

## Differences

- On this synthetic dataset, `prepare.py` encodes with `libx264 -preset ultrafast` (CAVLC, no deblocking, `g=8`, `B=0`), which is 2.2–2.5× larger than `prime_for`'s default `preset=veryfast`. Under `budget=1.3`, `source` is excluded even though `ultrafast` decodes faster on CPU. On NVDEC alone, `-bf 0` is faster than source (`3.01` vs `4.08 ms/clip`).
- On real-world AV1 robot data (`lerobot/droid_100`, 32,212 frames), priming to H.264 `-bf 0` speeds up decoding from `1,548 clips/s` to `2,111 clips/s` (`GOP=0.5 s`, ×1.36) and `2,620 clips/s` (`GOP=0.25 s`, ×1.69).
- Note: `forebay.Tensor("state", pad=4)` already returns dense `(16, 4)` `torch.float32` without offsets.
