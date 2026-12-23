"""What this process may use of the host: CPU cores and RAM.

Read from the CPU affinity mask, cgroup v2 or v1 limits and /proc/meminfo, whichever is smallest
(Windows: the OS's available physical memory and working set).

Some sandboxes hide their limits (gVisor-based containers such as Modal's report the host's RAM and
cores, with no cgroup files). There, state them once per process with forebay.host.limits(cores=,
ram_gb=); everything in forebay that sizes itself to the machine (default thread counts,
forebay.tune's RAM budget and grids, explain's advice, prime's memory checks) reads them from here.
A pipeline's default thread count is its process's share of `cores()` (see `Pipeline.to_torch`).

The built-in stages on the CPU run on a worker pool: a pipeline's own
(`forebay.tuning.Stages(threads=)`, default the process's share of the cores), or, for direct calls
outside a pipeline, one of `cores()` workers shared by the process (`stage_pool`)."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forebay._forebay import CpuPool

_LIMITS: dict[str, int | None] = {"cores": None, "ram_bytes": None}


def limits(cores: int | None = None, ram_gb: float | None = None) -> None:
    """State this process's CPU cores and RAM when the host cannot tell.

    The stated values cap what is detected, never raise it.

    Args:
        cores: CPU cores this process may use, its own share when several processes share the
            machine: a data-parallel pipeline does not divide it again among the GPUs. `None`
            detects it.
        ram_gb: RAM in GB this process may use. `None` detects it.

    Raises:
        ValueError: `cores` is below 1 or `ram_gb` is not positive.
    """
    if cores is not None and int(cores) < 1:
        raise ValueError("cores: at least 1")
    if ram_gb is not None and ram_gb <= 0:
        raise ValueError("ram_gb: positive")
    _LIMITS["cores"] = None if cores is None else int(cores)
    _LIMITS["ram_bytes"] = None if ram_gb is None else int(ram_gb * 1e9)


def stated_cores() -> int | None:
    """Return the cores stated with `limits(cores=)`, or `None` when none were stated.

    A stated value is this process's own share: a data-parallel pipeline takes it whole rather than
    dividing it among the GPUs it sees."""
    return _LIMITS["cores"]


def _cgroup_dirs() -> list[str]:
    """Return this process's cgroup directories, innermost first.

    The v2 unified path comes first, then the v1 per-controller mounts under
    /sys/fs/cgroup/<controller>."""
    out: list[str] = []
    try:
        with open("/proc/self/cgroup") as f:
            lines = [line.strip().split(":", 2) for line in f if line.strip()]
    except OSError:
        return out
    for _, ctrl, rel in lines:
        bases = (
            ["/sys/fs/cgroup"] if ctrl == "" else [f"/sys/fs/cgroup/{c}" for c in ctrl.split(",")]
        )
        for base in bases:
            d = base + rel
            while True:
                out.append(d)
                if d == base or len(d) <= len(base):
                    break
                d = os.path.dirname(d)
    return out


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _cgroup_cpu_limit() -> float | None:
    best: float | None = None
    for d in _cgroup_dirs():
        v2 = _read(os.path.join(d, "cpu.max"))
        if v2:
            q, _, p = v2.partition(" ")
            if q != "max" and p:
                best = min(best or 1e9, int(q) / int(p))
        q1, p1 = (
            _read(os.path.join(d, "cpu.cfs_quota_us")),
            _read(os.path.join(d, "cpu.cfs_period_us")),
        )
        if q1 and p1 and int(q1) > 0 and int(p1) > 0:
            best = min(best or 1e9, int(q1) / int(p1))
    return best


def cores() -> int:
    """Return the CPU cores this process may use.

    This is the affinity mask, capped by a cgroup CPU quota and by `limits(cores=)`; at least 1.
    """
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    q = _cgroup_cpu_limit()
    if q is not None:
        n = min(n, max(1, int(q)))
    if _LIMITS["cores"] is not None:
        n = min(n, _LIMITS["cores"])
    return max(1, n)


def _meminfo(key: str) -> int | None:
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith(key + ":"))
    except (OSError, StopIteration, ValueError):
        return None


def available_ram_bytes() -> int:
    """Return the host RAM in bytes this process can still use.

    This is the smallest of: `MemAvailable`; under a cgroup v2 or v1 memory limit, the limit minus
    what the group uses, its page cache left out (the kernel gives that back); and under
    `limits(ram_gb=)`, that limit minus this process's resident set.
    """
    avail = _meminfo("MemAvailable") or _native_memory()[0] or 0
    for d in _cgroup_dirs():
        for lim_f, use_f, cached in (
            ("memory.max", "memory.current", ("inactive_file", "active_file")),
            (
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                ("total_inactive_file", "total_active_file"),
            ),
        ):
            lim = _read(os.path.join(d, lim_f))
            # cgroup v1 "unlimited" is ~2^63.
            if lim and lim != "max" and lim.isdigit() and int(lim) < (1 << 60):
                used = int(_read(os.path.join(d, use_f)) or 0)
                stat = (_read(os.path.join(d, "memory.stat")) or "").splitlines()
                pages = sum(int(v) for k, _, v in (x.partition(" ") for x in stat) if k in cached)
                avail = min(avail, int(lim) - max(used - pages, 0))
    if _LIMITS["ram_bytes"] is not None:
        avail = min(avail, _LIMITS["ram_bytes"] - rss_bytes())
    return max(avail, 0)


def rss_bytes() -> int:
    """Return this process's resident set size, in bytes.

    It is read from `/proc/self/statm` on Linux and from the working set on Windows, and is 0 where
    neither is available."""
    v = _read("/proc/self/statm")
    if v:
        return int(v.split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return _native_memory()[1] or 0


def _native_memory() -> tuple[int | None, int | None]:
    """`(available RAM, resident set)` from the OS where there is no /proc (Windows, macOS)."""
    from forebay import _forebay

    return _forebay.host_memory()


_STAGE_POOL: ContextVar["CpuPool | None"] = ContextVar("forebay_stage_pool", default=None)
_SHARED_POOLS: dict[int, "CpuPool"] = {}


def stage_pool() -> "CpuPool":
    """Return the worker pool that the built-in CPU stages run on at this moment.

    Inside a CPU pipeline's stages, this is the pipeline's own pool, sized by
    `forebay.tuning.Stages(threads=)` and by default `cores()` workers. Elsewhere, as in a direct
    call of `forebay.augment.fused` or `forebay.mixup.apply`, it is a pool of `cores()` workers
    shared by the whole process.

    Returns:
        A `forebay._forebay.CpuPool`.
    """
    p = _STAGE_POOL.get()
    if p is not None:
        return p
    from forebay import _forebay
    from forebay._once import once

    n = cores()
    return once(_SHARED_POOLS, n, lambda: _forebay.CpuPool(n))


@contextmanager
def using_stage_pool(pool: "CpuPool") -> Generator[None]:
    """Run the built-in CPU stages called inside the `with` block on `pool`.

    Inside the block, `stage_pool` returns `pool`.

    Args:
        pool: The pool, a `forebay._forebay.CpuPool(threads)`.

    Yields:
        Nothing. The previous pool is restored when the block exits.
    """
    tok = _STAGE_POOL.set(pool)
    try:
        yield
    finally:
        _STAGE_POOL.reset(tok)
