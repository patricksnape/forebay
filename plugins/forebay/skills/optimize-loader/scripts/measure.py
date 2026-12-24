"""Measure a loader's delivered rate honestly: time-boxed, after a warm-up, with the batch consumed on its device.

    from measure import measure, machine_load
    print(measure(pipe.steps, seconds=20))                   # a forebay pipeline (yields (step, batch))
    print(measure(lambda: iter(torch_loader), seconds=20))   # any other loader, for the before / after table
    print(measure(pipe.steps, step=train_step))              # with your training step: the rate training sees

`make()` must return a fresh iterable for each call (`pipe.steps()`, a DataLoader iterator, a generator). The rate is
samples per second over at least `min_batches` batches or `seconds`, whichever ends later, after `warm_s` seconds of
warm-up. Every batch is synchronised on its CUDA device before the clock reads it, so asynchronous copies are
not mistaken for speed. `ram_added_gb` is the machine's anonymous + shared memory above the value at the start
(it covers every worker process; run on an otherwise idle machine).

Run each loader's repeats back to back on warm data, and check `machine_load()` first: another job on the machine
changes the numbers.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any


def _batch(item: Any) -> Any:
    """The batch of an iterator's item: forebay yields `(step, batch)`, other loaders the batch."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int):
        return item[1]
    return item


def _samples(batch: Any) -> int:
    """The number of samples in a batch: the first dimension of its first array or tensor."""
    vals = batch.values() if isinstance(batch, dict) else batch if isinstance(batch, (list, tuple)) else [batch]
    for v in vals:
        shape = getattr(v, "shape", None)
        if shape:
            return int(shape[0])
    raise ValueError("no array or tensor in the batch to count samples from")


def _sync(batch: Any) -> None:
    """Wait for the batch's CUDA work (no-op for host data)."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _ram_used() -> int:
    """The machine's AnonPages + Shmem in bytes (/proc/meminfo; 0 where it does not exist)."""
    try:
        kv = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                kv[k] = int(v.split()[0]) * 1024
        return kv["AnonPages"] + kv["Shmem"]
    except (OSError, KeyError):
        return 0


def machine_load() -> str:
    """The 1-minute load average against the core count, for the report ('busy' above half the cores)."""
    try:
        load = os.getloadavg()[0]
    except OSError:
        return "unknown"
    cores = os.cpu_count() or 1
    return f"load {load:.1f} on {cores} cores" + (" (busy: numbers will be low and noisy)" if load > cores / 2 else "")


def measure(make: Callable[[], Iterable[Any]], seconds: float = 20.0, warm_s: float = 5.0, min_batches: int = 10,
            step: Callable[[Any], Any] | None = None) -> dict[str, float]:
    """Delivered samples/s of `make()`'s batches (with `step(batch)` applied, when given), and the RAM it added."""
    base = _ram_used()
    peak = [base]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.2):
            peak[0] = max(peak[0], _ram_used())

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    t_make = time.perf_counter()
    it = iter(make())
    first_s = None
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < warm_s:  # (start-up and warm-up, not timed)
            b = _batch(next(it))
            if first_s is None:
                first_s = time.perf_counter() - t_make
            if step is not None:
                step(b)
            _sync(b)
        n = batches = 0
        t0 = time.perf_counter()
        while batches < min_batches or time.perf_counter() - t0 < seconds:
            b = _batch(next(it))
            if step is not None:
                step(b)
            _sync(b)
            n += _samples(b)
            batches += 1
        wall = time.perf_counter() - t0
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()
        stop.set()
        sampler.join()
    return {"samples_per_s": n / wall, "batches": batches, "seconds": wall,
            "first_batch_s": first_s if first_s is not None else float("nan"),
            "ram_added_gb": (peak[0] - base) / 1e9}
