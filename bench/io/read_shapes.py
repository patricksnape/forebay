"""Read shapes over a slow object store: which shuffle, window and primed group size reads fastest, and what each
costs in batch diversity.

    python bench/io/read_shapes.py S3_DATASET OUT_PREFIX --endpoint http://localhost:9000 [--rounds 3] [--seconds 20]

S3_DATASET is a packed forebay dataset on the store (for example the ImageNet-500 validation set as Lance); OUT_PREFIX
an S3 prefix for the primed copies (`<prefix>/g<N>`, made when absent). The store should have realistic latency:
locally, rustfs with `tc qdisc replace dev eth0 root netem delay 20ms limit 100000` in its container (time to first
byte about 40 ms).

Configurations: the dataset as stored with a global shuffle, `Runs(k)`, `Blocks(b, w)` (`Blocks(256, 16)` also with
a 1 GiB read arena) and window plans of several block sizes; and primed copies with `group_rows` 16, 64 and 256, each read item by item and in blocks. Each is
measured with a small training step (a strided convolution and a linear layer, so the loader is the limit) for
`--seconds` after a warm-up, in `--rounds` interleaved rounds (every configuration once per round), and reports:
samples/s (median and range), requests and MB read per sample (the lane's IO stats), the largest class's share of a
batch (the plan view, 20 steps), and `tradeoffs()`'s predicted rate and requests per sample where it has a row.
Results go to OUT.json (`--json`) and a table on stdout.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

import forebay
from forebay.priming import primed_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plugins/forebay/skills/optimize-loader/scripts"))
from measure import machine_load, measure  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_step():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 7, stride=4), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                                torch.nn.Flatten(), torch.nn.Linear(32, 1000)).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    def step(item):
        _, b = item
        loss = torch.nn.functional.cross_entropy(model(b["image"]), b["label"] % 1000)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step


def pipeline(ds, **plan_kw):
    return (forebay.Pipeline(forebay.Plan(ds, global_batch_size=256, seed=0, **plan_kw), forebay.Image(), forebay.Fields("label"))
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(MEAN, STD)))


def io_numbers(pipe, samples: int) -> tuple[float, float]:
    """(requests, MB) per sample from the lanes' IO stats text."""
    reads = mb = 0.0
    for s in pipe.stats().get("io", []):
        m = re.match(r"(\d+) reads \((\d+) parts, ([\d.]+) MB\)", s)
        if m:
            reads += int(m.group(1))
            mb += float(m.group(3))
    return reads / max(samples, 1), mb / max(samples, 1)


def batch_mix(pipe, steps: int = 20) -> float:
    s = pipe.plan.view(steps=steps, columns=("label",)).samples
    lab, st = np.asarray(s["label"]), np.asarray(s["step"])
    return float(np.mean([np.bincount(lab[st == j]).max() / (st == j).sum() for j in range(steps)]))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("out_prefix")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--groups", default="16,64,256")
    ap.add_argument("--json", default="read_shapes.json")
    a = ap.parse_args(argv)
    E = a.endpoint
    ds = forebay.Dataset(a.dataset, endpoint=E)
    print(machine_load(), flush=True)

    configs: dict[str, object] = {
        "global": dict(),
        "Runs(16)": dict(shuffle=forebay.Runs(16)),
        "Runs(64)": dict(shuffle=forebay.Runs(64)),
        "Runs(256)": dict(shuffle=forebay.Runs(256)),
        "Blocks(64,16)": dict(shuffle=forebay.Blocks(64, 16)),
        "Blocks(256,16)": dict(shuffle=forebay.Blocks(256, 16)),
        "StorageWindow(2MB)": dict(window=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=2)),
        "StorageWindow(8MB)": dict(window=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=8)),
        "StorageWindow(32MB)": dict(window=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=32)),
    }
    makers = {name: (lambda kw=kw: pipeline(ds, **kw)) for name, kw in configs.items()}
    # A block shuffle merges the reads of up to a quarter of the read arena (256 MiB by default): Blocks(256, 16)
    # needs 16 x 256 images, about 230 MB of ImageNet, so it merges only with a larger arena.
    tunings = {"Blocks(256,16) arena 1GB": forebay.Tuning(io=forebay.tuning.IO(read_arena_mb=1024))}
    makers["Blocks(256,16) arena 1GB"] = makers["Blocks(256,16)"]
    predicted = {}
    try:
        cands = [dict(kw, **({"window": None} if "window" not in kw else {})) for kw in configs.values()]
        t = pipeline(ds).tradeoffs(candidates=cands, print_report=False)
        for name, row in zip(configs, t, strict=True):  # (rows in the candidates' order)
            predicted[name] = (row["samples_per_s"], row["gets_per_sample"])
    except Exception as e:  # noqa: BLE001 (a prediction is a bonus, not a requirement)
        print(f"tradeoffs: {type(e).__name__}: {e}", flush=True)

    for g in [int(x) for x in a.groups.split(",") if x]:
        out = f"{a.out_prefix.rstrip('/')}/g{g}"
        try:
            primed_pipeline(pipeline(ds), out, endpoint=E)
            print(f"g{g}: reusing {out}", flush=True)
        except Exception:  # noqa: BLE001 (absent: make it)
            t0 = time.time()
            rep = forebay.priming.prime_for(pipeline(ds), out, group_rows=g, endpoint=E)
            print(f"g{g}: primed in {time.time() - t0:.0f} s; {rep.stored_bytes / 1e9:.2f} GB", flush=True)
        for reads in (forebay.Reads.ITEMS, forebay.Reads.BLOCKS):
            name = f"primed g{g} {reads.name.lower()}"
            makers[name] = (lambda out=out, reads=reads: primed_pipeline(pipeline(ds), out, endpoint=E, reads=reads))

    step = make_step()
    rates: dict[str, list[float]] = {k: [] for k in makers}
    io: dict[str, tuple[float, float]] = {}
    for rnd in range(a.rounds):
        for name, make in makers.items():
            holder = {}

            def it(make=make, holder=holder, name=name):
                holder["p"] = make().to_torch("cuda:0", tuning=tunings.get(name))
                return holder["p"]
            r = measure(it, seconds=a.seconds, warm_s=5, step=step)
            rates[name].append(r["samples_per_s"])
            if rnd == 0:
                io[name] = io_numbers(holder["p"], int(r["samples_per_s"] * (r["seconds"] + 5)))
            print(f"round {rnd} {name:22s} {r['samples_per_s']:9,.0f}/s", flush=True)

    rows = []
    for name, make in makers.items():
        v = rates[name]
        rows.append(dict(config=name, median=statistics.median(v), low=min(v), high=max(v),
                         requests_per_sample=io[name][0], mb_per_sample=io[name][1], max_class_share=batch_mix(make()),
                         predicted=predicted.get(name, (None, None))[0],
                         predicted_requests=predicted.get(name, (None, None))[1]))
    Path(a.json).write_text(json.dumps(rows, indent=1))
    print(f"\n{'config':22s} {'samples/s (range)':>24s} {'req/sample':>10s} {'MB/sample':>9s} {'max class':>9s} "
          f"{'predicted':>10s}")
    for r in rows:
        pred = f"{r['predicted']:,.0f}" if r["predicted"] else ""
        print(f"{r['config']:22s} {r['median']:9,.0f} ({r['low']:,.0f}-{r['high']:,.0f}) "
              f"{r['requests_per_sample']:10.3f} {r['mb_per_sample']:9.3f} {r['max_class_share']:9.4f} {pred:>10s}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
