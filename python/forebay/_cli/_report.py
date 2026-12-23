"""`forebay report`: sampling strategies compared on a dataset."""

from __future__ import annotations

import argparse
import json
import math
import sys

from forebay._cli._parser import Command


def _report(a: argparse.Namespace) -> None:
    import forebay

    plan = forebay.Plan(
        forebay.Dataset(a.dataset_dir, endpoint=a.endpoint), global_batch_size=a.global_batch_size
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(
        forebay.RandomResizedCrop(224), forebay.HFlip()
    )
    results = forebay.quality.compare(
        pipe,
        epochs=a.epochs,
        html_path=a.html_path,
        storage=forebay.quality.StorageModel(
            latency_ms=a.latency_ms, bandwidth_gbps=a.bandwidth_gbps, concurrency=a.concurrency
        ),
        decode_ms_per_sample=a.decode_ms_per_sample,
        decode_threads=a.decode_threads,
    )
    finite = {
        name: {k: v for k, v in r.items() if not isinstance(v, float) or math.isfinite(v)}
        for name, r in results.items()
    }
    print(json.dumps(finite, indent=1, default=str))
    print(f"written to {a.html_path}", file=sys.stderr)


def add(commands: Command) -> None:
    """Add `forebay report`."""
    p = commands.leaf(
        "report",
        _report,
        "compare sampling strategies on a dataset of images",
        "Write an HTML report of what each sampling strategy does to the batches and what it costs "
        "to read, and print its numbers as JSON. It reads the manifest only, and needs no GPU.",
        python="forebay.quality.compare, which takes any pipeline and your own strategies",
    )
    p.positional("dataset_dir", "the dataset, with a column named image")
    p.option("global_batch_size", "the batch size", type=int, default=256, metavar="N")
    p.option("epochs", "how many epochs to plan", type=int, default=3, metavar="N")
    p.option("html_path", "where to write the report", default="plan_report.html", metavar="FILE")
    p.option("latency_ms", "the storage's latency", type=float, metavar="MS")
    p.option("bandwidth_gbps", "the storage's bandwidth", type=float, metavar="GBPS")
    p.option("concurrency", "how many requests are in flight", type=int, metavar="N")
    p.option("decode_ms_per_sample", "the time to decode a sample", type=float, metavar="MS")
    p.option("decode_threads", "how many threads decode", type=int, default=1, metavar="N")
    p.endpoint()
