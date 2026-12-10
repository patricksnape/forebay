"""Consume a loader and measure it: rate, CPU, memory, GPU, waits."""
from __future__ import annotations

import os
import threading
import time

import psutil


def _tree(p: psutil.Process) -> list[psutil.Process]:
    try:
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return [p]


def _cpu_seconds(p: psutil.Process) -> float:
    """User + system CPU of the process tree, including reaped children."""
    total = 0.0
    for q in _tree(p):
        try:
            t = q.cpu_times()
            total += t.user + t.system
            if q.pid == p.pid:
                total += t.children_user + t.children_system
        except psutil.Error:
            pass
    return total


class Sampler(threading.Thread):
    """Samples PSS of the process tree and NVML utilisation every `period` seconds."""

    def __init__(self, period: float = 0.5, gpu: int = 0):
        super().__init__(daemon=True)
        self.period, self.stop_ev = period, threading.Event()
        self.proc = psutil.Process(os.getpid())
        self.pss_peak = 0
        self.gpu_util: list[float] = []
        self.dec_util: list[float] = []
        self.nv = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(gpu))
        except Exception:
            pass

    def run(self):
        while not self.stop_ev.wait(self.period):
            pss = 0
            for q in _tree(self.proc):
                try:
                    pss += q.memory_full_info().pss
                except psutil.Error:
                    pass
            self.pss_peak = max(self.pss_peak, pss)
            if self.nv:
                nv, h = self.nv
                try:
                    self.gpu_util.append(nv.nvmlDeviceGetUtilizationRates(h).gpu)
                    self.dec_util.append(nv.nvmlDeviceGetDecoderUtilization(h)[0])
                except Exception:
                    pass

    def stop(self):
        self.stop_ev.set()
        self.join()


def _arrays(batch):
    """The arrays of a batch (a tensor, a JAX array, or a dict / list / tuple of them), in order."""
    if hasattr(batch, "shape") and hasattr(batch, "dtype"):
        return [batch]
    if isinstance(batch, dict):
        batch = list(batch.values())
    if isinstance(batch, (list, tuple)):
        return [a for b in batch for a in _arrays(b)]
    return []


def _first_tensor(batch):
    a = _arrays(batch)
    return a[0] if a else None


def _to_gpu(batch, dev):
    """Torch host tensors to `dev` (a loader that delivers host batches pays the copy); others as they are."""
    try:
        import torch
    except ImportError:
        return batch
    if isinstance(batch, torch.Tensor):
        return batch.to(dev, non_blocking=True)
    if isinstance(batch, dict):
        return {k: _to_gpu(v, dev) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_gpu(b, dev) for b in batch)
    return batch


def _sync(batch):
    """Wait until the batch is ready on the GPU: JAX arrays block, torch synchronizes its device."""
    arrays = _arrays(batch)
    if any(type(a).__module__.startswith("jax") for a in arrays):
        import jax

        jax.block_until_ready(arrays)
    else:
        import torch

        torch.cuda.synchronize()


def _gpu_sleep_cycles(ms: float) -> int:
    """Cycles for torch.cuda._sleep that take about `ms` on this GPU (calibrated once)."""
    import torch

    n = 1_000_000
    torch.cuda._sleep(n)
    torch.cuda.synchronize()
    t = time.perf_counter()
    torch.cuda._sleep(n)
    torch.cuda.synchronize()
    per_ms = n / ((time.perf_counter() - t) * 1e3)
    return int(per_ms * ms)


def consume(make_loader, *, warmup: int, batches: int, step_ms: float = 0.0, device: str = "cuda") -> dict:
    """Build the loader, skip `warmup` batches, then time `batches` batches.

    Each batch is moved to `device` (if not already there) and the host waits for the GPU; with
    `step_ms`, the consumer then sleeps that long (a fixed-pace training step), so the run measures
    what the loader costs at that rate rather than at its maximum.
    """
    import numpy as np

    dev = device
    proc = psutil.Process(os.getpid())
    t_build = time.perf_counter()
    it = iter(make_loader())
    first = None
    for i in range(warmup):
        b = _to_gpu(next(it), dev)
        _sync(b)
        if first is None:
            first = time.perf_counter() - t_build
    sampler = Sampler()
    sampler.start()
    cpu0, t0 = _cpu_seconds(proc), time.perf_counter()
    waits, samples = [], 0
    for _ in range(batches):
        tw = time.perf_counter()
        b = next(it)
        b = _to_gpu(b, dev)
        _sync(b)
        waits.append(time.perf_counter() - tw)
        samples += _first_tensor(b).shape[0]
        if step_ms > 0:
            # Host-side pacing (a training step of this length). A GPU busy-wait would also stall
            # loaders that copy on their own CUDA streams (FFCV), so it is not used.
            time.sleep(step_ms / 1e3)
    wall = time.perf_counter() - t0
    cpu = _cpu_seconds(proc) - cpu0
    sampler.stop()
    shape = list(_first_tensor(b).shape)
    w = np.array(waits) * 1e3
    return {
        "samples": samples,
        "wall_s": wall,
        "samples_per_s": samples / wall,
        "cpu_cores": cpu / wall,
        "cpu_ms_per_sample": cpu / samples * 1e3,
        "pss_peak_gb": sampler.pss_peak / 1e9,
        "gpu_util_mean": float(np.mean(sampler.gpu_util)) if sampler.gpu_util else None,
        "dec_util_mean": float(np.mean(sampler.dec_util)) if sampler.dec_util else None,
        "wait_ms_p50": float(np.percentile(w, 50)),
        "wait_ms_p99": float(np.percentile(w, 99)),
        "first_batch_s": first,
        "batch_shape": shape,
        "step_ms": step_ms,
    }
