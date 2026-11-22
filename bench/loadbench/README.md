# loadbench

Cross-framework data-loading benchmark for forebay. Every loader produces the same batches (same shapes,
dtype, device); the harness consumes them with a null or fixed-duration GPU step and records throughput,
CPU core-seconds, memory (PSS over the process tree, so DataLoader workers count), GPU/NVDEC use and
time to first batch. Plan and baselines: claude-notes `2026-11-21-fast-dataloader-design/bench-plan.md`.

    python -m loadbench.run images.torch_folder --cfg '{"root": ".../imagenette2/train", "workers": 6}'

Each framework runs in its own venv (their pins conflict); results append to `$LOADBENCH_OUT`
(default `~/.cache/claude-scratch/loadbench/results.jsonl`).
