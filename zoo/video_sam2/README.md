# Video segmentation masklets + prompt points (SAM2 pattern)

## Original loader

Models SAM2-style video object segmentation input: 8-frame H.264 clips paired with aligned binary object masklets (`[T, H, W]` `uint8`) and a foreground prompt point sampled per frame after coherent horizontal flip. `reference.py` decodes video frames via PyAV and loads `.npy` masklets in Python workers; `reference_optimized.py` optimizes PyAV decoding and collation.

## Forebay pipeline

Uses native `forebay.Tensor("mask", rate=10.0, role=forebay.Role.MASK, belongs_to="video")` alongside `forebay.Video("media")` (removing the earlier `AttachMasklet` `.npy` sidecar `.map`), `forebay.Clips(frames=T_CLIP, fps=10.0, at=forebay.Anywhere())`, `.transform(forebay.HFlip(0.5))`, and a small GPU `.map(_sample_prompt)` that computes each frame's mask centroid.

## Data

    python zoo/video_sam2/prepare.py OUT_DIR [--n 32] [--frames 32] [--size 256]

Generates 32 synthetic H.264 MP4 clips (`32×256×256`, `10 fps`, `libx264 -g 8 -crf 23 -preset ultrafast`) containing a bright moving circle and matching binary masklets, writing them to `OUT_DIR/index` via `forebay.writer.write` (plus raw `videos/` and `masks/` for the torch baselines).

## Check

`python zoo/video_sam2/check.py OUT_DIR`:

| | result |
|---|---|
| `video` / `mask` | `(4, 8, 3, 256, 256)` `uint8` / `(4, 8, 256, 256)` `uint8` (`{0, 1}`) |
| prompt hits inside masklet (`check.py`) | `32 / 32` |
| full epoch as-is / after `prime_for` | `384 / 384`, `fg_mean=159.9`, `bg_mean=41.7` (both identical) |
| failures | 0 |

## Throughput

`bench.py OUT_DIR`; Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `B=4`, `ZOO_QUICK=1`, warm cache:

| | samples/s | RAM / VRAM | first batch (warm) |
|---|---:|---:|---:|
| upstream default (8 w, pf 4) | 288 | 1.3 / 0.2 GB | 0.36 s |
| optimized torch (16 w, pf 2) | 312 (×1.08) | 1.4 / 0.2 GB | 0.55 s |
| forebay default | 3,988 (×13.86) | 1.3 / 0.6 GB | 0.33 s |
| forebay tuned (`loader.lookahead=64, io.inline_first=True, video.sessions=2`) | **4,780** (×16.61 vs up / ×15.33 vs opt) | 1.4 / 0.8 GB | 0.35 s |
| forebay primed (`-bf 0`, `veryfast`, `budget=1.3`) | 3,861 | — | — |

## Differences

- Replacing the earlier Python `AttachMasklet` `.npy` sidecar with native `Tensor("mask", rate=10.0, role=MASK)` lifted `forebay default` from `3,191` to `3,988 clips/s` (+25%) and `forebay tuned` from `3,437` to `4,780 clips/s` (+39%), and fixed priming row-order alignment (`fg_mean=159.9`, `bg_mean=41.7` before and after `prime_for`).
- Priming this synthetic `libx264 -preset ultrafast` source to `preset=veryfast` (`-bf 0`) is slightly slower on CPU decode (`3,861` vs `3,988 clips/s`) because `veryfast` is 2.2–2.5× smaller and excludes `source` under `budget=1.3`; on NVDEC alone, `-bf 0` is faster than source (`1.69` vs `2.21 ms/clip`).
