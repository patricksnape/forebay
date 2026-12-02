# A/B of two builds

Interleaved runs of the same GPU-path benchmarks (image, timm recipe, video in `ab_bench.py`; patches and audio
in `ab_bench2.py`) under two environments, to tell a change's effect from machine noise.

- `ab_run.sh OUTDIR ROUNDS`: a warm-up, then ROUNDS of old / new alternating.
- `ab_quiet.sh OUTDIR ROUNDS`: waits for a quiet machine (1-minute load below 1.5 for 2 minutes) first, and logs
  the load of every round.
- `ab_summary.py OUTDIR`: per benchmark, the median of each side and the change in percent.

The environments are virtualenvs under `~/.cache/claude-scratch`: `lb-ab-old` (the build before the change) and
`lb-main` (the build under test), each with forebay installed. The data are the zoo's, under
`~/.cache/claude-scratch/datasets`.
