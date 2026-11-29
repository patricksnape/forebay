# Robotics: LeRobot v3.0 (pusht, diffusion-policy delta_timestamps)

Canonical (huggingface/lerobot datasets, ported in reference.py): delta indices round(s x fps);
query rows anchor + delta clamped to the episode's rows with {key}_is_pad; video frames at the
queried rows' timestamps + the episode's from_timestamp (all 206 episodes are one AV1 mp4).
Deltas: image / state (-0.1, 0) s, action (-0.1 .. 1.4) s (16).

forebay, on the dataset as-is: `forebay.index.files(DIR, [the mp4], column="media")` (a sidecar media index
under DIR; the video untouched), one `UnitTable` unit per frame (anchor + offsets, `clamp` = its
episode's span), `.video(frames=2, offsets=(-0.1, 0), decode=forebay.VideoDecode.CPU)` (AV1 via libdav1d),
`.offsets(state, (-1, 0), groups=episode)`, `.offsets(action, (-1 .. 14), groups=episode)`.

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
  mapping for Ampere+ GPUs.
- FIXED: videos indexed in place by index_files (sidecar media indexes, planner columns).
- FIXED (gap B): row-offset gathers for non-video keys (`Pipeline.offsets`, clamped to contiguous
  groups, *_is_pad); offset video frames clamped to a per-unit span (`UnitTable(clamp=)`: episodes
  inside one video).
- FIXED (gap C): several video columns per pipeline (`.video(column="cam_a")...video(column="cam_b")`,
  one plan: same units / starts / draws per camera; batch[camera], batch[camera + ".frame"]);
  index_table indexes every video file column in place (`<column>_index` sidecars).
- GPU AV1 decode needs NVDEC AV1 (Ampere+); this Turing GPU decodes AV1 on the CPU.
- Memory (fixed 2026-11-27): the lane added +0.7 GB (+3.9 GB at lookahead 32), which was not the
  read arena: the clips planned at once each parsed their own copy of the video's media index (one
  pusht row, ~1 MB parsed, ~2,000 in flight at lookahead 16), and each clip re-sorted the video's
  25,650-frame timeline six times (also the throughput limit: 2.7k clips/s). Indexes now load once
  per media (single flight) with a cached per-video timeline: +0.0 GB, 29k clips/s.