"""The host decoded pool (audio rows, patch chunks) evicts by next use: the plan says when each
value is needed again, so a full pool drops the value needed furthest ahead. The batches never
depend on the pool. CPU only."""

import os
import subprocess
from collections import OrderedDict

import numpy as np
import pytest

import forebay as fb

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0, reason="needs ffmpeg"
)


def _dataset(tmp_path, n=24):
    paths = []
    for i in range(n):
        p = str(tmp_path / f"{i}.wav")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={200 + 20 * i}:duration=1",
                "-ar",
                "16000",
                "-ac",
                "1",
                p,
            ],
            check=True,
        )
        paths.append(p)
    fb.index.table(
        str(tmp_path / "ds"),
        {"audio": paths, "label": list(range(n)), "duration": [1.0] * n},
        file_columns={"audio": fb.index.File()},
    )
    return fb.Dataset(str(tmp_path / "ds"))


def _pipe(ds, pool_mb):
    # Every row 4 times an epoch; a 1 MiB pool holds 16 of the 24 rows (16000 float32 samples each).
    plan = fb.Plan(ds, global_batch_size=8, seed=0, weights=[4.0] * 24, units=fb.Spans(seconds=1.0))
    tuning = fb.Tuning(
        pools=fb.tuning.Pools(decoded_pool_mb=pool_mb), loader=fb.tuning.Loader(threads=2)
    )
    return fb.Pipeline(plan, fb.Audio(rate=16000, mono=True)).tuned(tuning)


def _fifo_hits(rows, cap):
    pool, hits = OrderedDict(), 0
    for r in rows:
        if r in pool:
            hits += 1
            continue
        if len(pool) >= cap:
            pool.popitem(last=False)
        pool[r] = True
    return hits


def test_pool_hits_follow_next_use_and_batches_do_not_change(tmp_path):
    ds = _dataset(tmp_path)
    # As this pipeline reads it: its tuning sizes the pool.
    pv = _pipe(ds, 1).view(steps=24)
    rows, hit = np.asarray(pv.samples["row"]), np.asarray(pv.samples["pool_hit"], bool)
    # Next use beats first-in-first-out on the same uses and pool size.
    assert hit.sum() > _fifo_hits(rows.tolist(), 16) > 0
    # A use hits only a row used before; every row's first use misses.
    first = {int(r): i for i, r in reversed(list(enumerate(rows)))}
    assert not any(hit[i] for i in first.values())

    def batches(pool_mb):
        it = _pipe(ds, pool_mb).steps()
        out = [np.asarray(next(it)[1]["audio"]).copy() for _ in range(12)]
        it.close()
        return out

    for a, b in zip(batches(0), batches(1)):
        np.testing.assert_array_equal(a, b)
