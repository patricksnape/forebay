"""Process-wide caches under racing threads: each object is made once (free-threaded Python
included)."""

import threading
import time

import forebay
from forebay._once import once


def _race(fn, n=16):
    """Run `fn` on `n` threads released together; return their results."""
    start, out = threading.Barrier(n), [None] * n

    def run(i):
        start.wait()
        out[i] = fn()

    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def test_once_makes_a_value_once_under_racing_threads():
    cache, made = {}, []

    def make():
        made.append(1)
        # A slow make: every thread misses while the first is still making it.
        time.sleep(0.05)
        return object()

    got = _race(lambda: once(cache, "k", make))
    assert len(made) == 1 and all(g is got[0] for g in got)


def test_once_can_be_nested():
    cache = {}
    assert (
        once(cache, "outer", lambda: once(cache, "inner", lambda: 1) + 1) == 2
        and cache["inner"] == 1
    )


def test_the_shared_stage_pool_is_one_pool():
    pools = _race(forebay.host.stage_pool)
    assert all(p is pools[0] for p in pools)
