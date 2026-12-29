# Dense 2D point tracking clips (CoTracker3 pattern)

## Original loader

Models CoTracker3-style video point tracking input: 12-frame clips sampled from H.264 videos paired with per-frame 2D point tracks (`[T, 64, 2]` `float32`) and visibility masks (`[T, 64]` `bool`), with coherent horizontal flip on both video and track coordinates. `reference.py` decodes video frames via PyAV and loads `.npz` tracks in Python workers; `reference_optimized.py` optimizes PyAV seek/decode and collation.

## Forebay pipeline

Zero-Python pipeline storing `tracks` and `vis` as raw blob tensor columns alongside H.264 `media`: `forebay.Clips(frames=T_CLIP, fps=12.0, at=forebay.Anywhere())`, `forebay.Video("media")`, `forebay.Tensor("tracks", rate=12.0, role=forebay.Role.POINTS_INDEX, belongs_to="video")`, `forebay.Tensor("vis", rate=12.0)`, and `.transform(forebay.HFlip(0.5))`.

## Data

    python zoo/track_cotracker/prepare.py OUT_DIR [--n 32] [--frames 24] [--n-pts 64] [--size 256]

Generates 32 synthetic H.264 MP4 clips (`24×256×256`, `12 fps`, `libx264 -g 8 -crf 22 -preset ultrafast`) with bright marker squares and matching dense point tracks + visibility masks, writing them to `OUT_DIR/index` via `forebay.writer.write` (plus raw `videos/` and `tracks/` for the torch baselines).

## Check

`python zoo/track_cotracker/check.py OUT_DIR`:

| | result |
|---|---|
| `video` / `tracks` / `vis` | `(4, 12, 3, 256, 256)` / `(4, 12, 64, 2)` / `(4, 12, 64)` |
| track hits on bright markers (`check.py`) | `2,988 / 2,988 (100.0000%)` |
| full epoch as-is / after `prime_for` | `24,114 / 24,114 (100.0000%)` / `24,032 / 24,032 (100.0000%)` |
| failures | 0 |

## Throughput

`bench.py OUT_DIR`; Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `B=4`, `ZOO_QUICK=1`, warm cache:

| | samples/s | RAM / VRAM | first batch (warm) |
|---|---:|---:|---:|
| upstream default (12 w, pf 2) | 307 | 1.2 / 0.2 GB | 0.41 s |
| optimized torch (8 w, pf 4) | 279 (×0.91) | 1.3 / 0.3 GB | 0.33 s |
| forebay default | 3,827 (×12.46) | 1.2 / 0.7 GB | 0.30 s |
| forebay tuned (`Tuning(defaults)`) | **3,862** (×12.58 vs up / ×13.86 vs opt) | 1.2 / 0.7 GB | 0.29 s |
| forebay primed (`-bf 0`, `veryfast`, `budget=1.3`) | 2,540 | — | — |

## Differences

- Replacing the earlier Python `AttachTracks` `.npz` sidecar with native `Tensor("tracks", rate=12.0, ...)` eliminated Python I/O and fixed priming row-order alignment (`100.0000%` hit rate after `prime_for`). Default throughput went from `4,064` to `3,827` (`-5.8%`, `3,862` tuned).
- `optimized torch` trailed `upstream default` because `av.seek()` + `thread_type="AUTO"` incurs seek/flush overhead on short 24-frame (`g=8`) clips.
- Priming this synthetic `libx264 -preset ultrafast` source to `preset=veryfast` (`-bf 0`) is slower on CPU decode (`2,540` vs `3,827 clips/s`) because `veryfast` is 2.2–2.5× smaller and excludes `source` under `budget=1.3`; on NVDEC alone, `-bf 0` is faster than source (`4.05` vs `5.04 ms/clip`).
