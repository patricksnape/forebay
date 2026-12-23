"""Distributed priming with Ray on one machine: shard, run the tasks as Ray tasks, commit; one pass vs two.

Primes one pipeline (a global shuffle over an object-store source, read out of storage order) three ways into
OUT_PREFIX/{p1,p2,auto}: one pass, two passes, and the automatic choice. Each wave of `priming.pending` runs as
Ray tasks (`--tasks` at a time, `--threads` transcode threads each), then `priming.commit`. Prints each
mode's wall time per wave and checks the primed datasets hold the same bytes, row for row. `--single` also
times one process running `forebay.prime` (the baseline the shards split up).

    python bench/priming/ray_prime.py SOURCE OUT_PREFIX --endpoint URL [--tasks 6] [--threads 2] [--file-mb 64]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import ray

import forebay
from forebay import _table, priming
from forebay.tools import _manifest as M


@ray.remote
def run(shard: priming.Shard, threads: int) -> int:
    """One task on a Ray worker: pure, idempotent, safe to retry."""
    return priming.run(shard, workers=threads)


def pipeline(src: str, endpoint: str) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(src, endpoint=endpoint), global_batch_size=256, seed=0, shuffle=forebay.Shuffle.GLOBAL)
    return forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(224), forebay.HFlip())


def prime_with_ray(pipe: forebay.Pipeline, out: str, endpoint: str, passes: int | None, tasks: int, threads: int,
                   file_mb: int) -> dict[str, float]:
    t0 = time.perf_counter()
    priming.shard(pipe, out, endpoint=endpoint, passes=passes, file_mb=file_mb, codec=forebay.Codec.JPEG)
    times = {"shard": time.perf_counter() - t0}
    wave = 0
    while todo := priming.pending(out, endpoint=endpoint):
        t = time.perf_counter()
        kind = "stage" if todo[0].stage else "write"
        refs, written = [], 0
        for s in todo:  # (at most `tasks` in flight)
            if len(refs) >= tasks:
                done, refs = ray.wait(refs, num_returns=1)
                written += sum(ray.get(done))
            refs.append(run.options(num_cpus=threads).remote(s, threads))
        written += sum(ray.get(refs))
        times[f"wave {wave} ({len(todo)} {kind})"] = time.perf_counter() - t
        wave += 1
    t = time.perf_counter()
    priming.commit(out, endpoint=endpoint)
    times["commit"] = time.perf_counter() - t
    times["total"] = time.perf_counter() - t0
    return times


def values(out: str, endpoint: str, rows: list[int]) -> list[bytes]:
    """The image bytes of `rows` in the primed dataset `out`."""
    man = forebay.Dataset(out, endpoint=endpoint).manifest_path()
    t = M.read_rows(man, endpoint)  # (a primed manifest is grouped: per-row locations from its index)
    objs = _table.tolist(_table.read(f"{man}/objects.arrow", endpoint)["path"])
    bucket = out.split("/")[2]
    got = []
    for r in rows:
        o, off, ln = (int(t[f"image_{k}"][r]) for k in ("object", "offset", "len"))
        with M.open_ranged(f"s3://{bucket}/{objs[o]}", endpoint) as f:
            f.seek(off)
            got.append(f.read(ln))
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--tasks", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--file-mb", type=int, default=64)
    ap.add_argument("--single", action="store_true")
    a = ap.parse_args()
    ray.init(num_cpus=a.tasks * a.threads, object_store_memory=1 << 30, include_dashboard=False,
             log_to_driver=False)
    pipe = pipeline(a.source, a.endpoint)
    results = {}
    for name, passes in (("p1", 1), ("p2", 2), ("auto", None)):
        out = f"{a.out}/{name}"
        results[name] = prime_with_ray(pipe, out, a.endpoint, passes, a.tasks, a.threads, a.file_mb)
        spec = priming._shards.load(out, a.endpoint)
        print(f"{name}: {spec.passes} pass(es), {spec.shards} shards, {spec.stages} staging tasks: "
              + ", ".join(f"{k} {v:.1f} s" for k, v in results[name].items()), flush=True)
    if a.single:
        t = time.perf_counter()
        forebay.priming.prime_for(pipe, f"{a.out}/single", codec=forebay.Codec.JPEG, endpoint=a.endpoint, verify=0,
                          file_mb=a.file_mb, passes=1, workers=a.tasks * a.threads)
        print(f"single process (prime_for, {a.tasks * a.threads} threads, one pass): "
              f"{time.perf_counter() - t:.1f} s", flush=True)
    n = M.read_meta(f"{a.out}/p1/_forebay", a.endpoint)["rows"]
    sample = np.random.default_rng(0).choice(n, 200, replace=False).tolist()
    ref = values(f"{a.out}/p1", a.endpoint, sample)
    for name in ("p2", "auto") + (("single",) if a.single else ()):
        same = values(f"{a.out}/{name}", a.endpoint, sample) == ref
        print(f"{name} == p1 on {len(sample)} sampled rows: {same}")


if __name__ == "__main__":
    main()
