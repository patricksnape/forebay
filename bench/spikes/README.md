# loader-spikes
Local benchmark spikes for the fast dataloader design (notes: claude-notes/2026-11-21-fast-dataloader-design).
- `roofline/bw.cu` — host memcpy, PCIe H2D/D2H pinned vs pageable, device D2D. `nvcc -O2 -std=c++17 -o bw bw.cu`
- `bench/decode_ffmpeg.py` — NVDEC vs CPU decode fps via ffmpeg. Test videos are generated into `data/` (gitignored).
- `s3bench/` — object_store ranged-GET sweep (read size x concurrency). `s3bench put` uploads test objects.
- `s3bench-crt/` — same sweep with mountpoint-s3-client (AWS CRT). Needs AWS_ACCESS_KEY_ID/SECRET env.
- S3 server: `rustfs/rustfs` container on :9000; latency via netshoot `tc netem` sidecar (see claude-notes).
- Results: `data/sweep_*.txt` (gitignored).
- `lance/lance_gate.py` — Lance blob datasets on the S3 endpoint: `write` / `layout` / `read` (sequential|random, --pipeline N).
  Venv: ~/.cache/claude-scratch/lance-venv (pylance 14.0.3). `DEDICATED` env sets dedicated_size_threshold.
- `lance/ab.sh` — interleaved raw-vs-Lance A/B (machine is often loaded; use A/B, not absolute numbers).
- `lance/bypass_check.py` — resolves blob descriptors to raw pack-file ranges and verifies bytes match.
- `lance/many_frags.py` — open + descriptor-fetch cost vs fragment count.
- `manifest/` — prototype Lance -> Arrow IPC manifest builder (Rust, lance 14.0.3). `build --strategy local|take`, `verify`.
  Heavy build (~1.8 GB binary with debug=1). Scale datasets: `lance/scale_dataset.py <name> <rows> <frags> <payload_bytes>`
  (run without -I so it can import lance_gate).
- `bench/gop_sim.py <clip_s> <frames_used> <n> random|aligned <files...>` — GOP over-read/over-decode simulation from
  an ffprobe packet index. Test media: Sintel (Blender, CC-BY) 3 min cut, NVENC GOP variants in `data/gop/`.
