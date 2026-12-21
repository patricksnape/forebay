import subprocess
import sys

# Imported before measuring, because torch itself is some 0.6 GB resident.
import torch

import forebay

# Called with arguments, the script is a child process that measures one
# pipeline in a fresh process.
if len(sys.argv) > 1:
    n = int(sys.argv[1])
    arena = float(sys.argv[2]) if len(sys.argv) > 2 else None
    tuning = forebay.Tuning(
        loader=forebay.tuning.Loader(max_batches_out=n),
        io=forebay.tuning.IO(read_arena_mb=arena),
    )
    plan = forebay.Plan(
        forebay.Dataset("data/ds"), global_batch_size=128, seed=0
    )
    pipe = (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
        .to_torch("cpu", tuning=tuning)
    )
    before = forebay.host.rss_bytes() >> 20
    steps = pipe.steps()
    for step, batch in steps:
        if step == 40:
            break
    # Measured while the loop is still open: closing it frees the pipeline's
    # buffers.
    print(
        f"max_batches_out={n}"
        + (f", read_arena_mb={sys.argv[2]}" if arena else "")
        + f": resident set +{(forebay.host.rss_bytes() >> 20) - before} MB after 41 steps",
        flush=True,
    )
    steps.close()
else:
    print(f"one batch: {128 * 3 * 224 * 224 >> 20} MB", flush=True)
    for args in (["1"], ["4"], ["16"], ["4", "256"]):
        subprocess.run([sys.executable, __file__, *args], check=True)
