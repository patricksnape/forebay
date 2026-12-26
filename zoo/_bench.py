"""Shared throughput harness for zoo entries: original loader vs forebay on the data as-is (indexed
in place, default settings) vs forebay primed for the pipeline (prime_for) + tuned for this machine
(forebay.tune). Every loader must deliver the same batch to the GPU (same content and dtype as the
training step would consume); rates are samples/s in steady state (after `warm` batches), median of
alternating runs (drift hits all alike), data warm in the page cache."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time

import threading

import numpy as np


def _tree(pid: int) -> list:
    """pid and all its descendants (DataLoader workers, decoder processes).

    From /proc/PID/task/PID/children where the kernel has it, else from every process's parent in /proc/*/stat
    (sandboxes such as gVisor, Modal's, omit the children file)."""
    if not os.path.exists(f"/proc/{pid}/task/{pid}/children"):
        parent = {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    with open(f"/proc/{d}/stat") as f:
                        parent[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    pass
        out, todo = [], [pid]
        while todo:
            p = todo.pop()
            out.append(p)
            todo.extend(c for c, pp in parent.items() if pp == p)
        return out
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            with open(f"/proc/{p}/task/{p}/children") as f:
                todo.extend(int(c) for c in f.read().split())
        except OSError:
            pass
    return out


#: How the host and GPU memory figures were measured on this machine ("pss" / "rss", "process" / "device"),
#: recorded with the results (sandboxes hide the per-process figures; see _pss_bytes, _gpu_bytes).
MEMORY_METHOD = {"ram": "pss", "vram": "process"}


def _pss_bytes(pids) -> int:
    """Proportional set size of the processes: shared pages (workers' shared memory, libraries)
    counted once over the tree; pinned host memory included; the page cache (the dataset) not."""
    total, found = 0, False
    for p in pids:
        try:
            with open(f"/proc/{p}/smaps_rollup") as f:
                for line in f:
                    if line.startswith("Pss:"):
                        total += int(line.split()[1]) * 1024
                        found = True
                        break
        except OSError:
            pass
    if found or not pids:
        return total
    # No smaps_rollup (gVisor, where VmRSS also counts shared mappings many times over): the sandbox's own
    # anonymous and shared memory from /proc/meminfo. Its only processes are the bench's, each page counts once,
    # and the page cache (the dataset) is left out, as with PSS.
    MEMORY_METHOD["ram"] = "sandbox"
    got = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                got[k] = int(v.split()[0]) * 1024
    except OSError:
        return 0
    return got.get("AnonPages", 0) + got.get("Shmem", 0)


def _sandboxed() -> bool:
    """Whether /proc hides per-process memory (gVisor: no smaps_rollup), as on Modal."""
    return not os.path.exists(f"/proc/{os.getpid()}/smaps_rollup")


def _gpu_bytes(pids) -> int:
    """GPU memory of the processes (NVML, every GPU): CUDA contexts, the loaders' buffers and
    PyTorch's caching allocator."""
    try:
        import pynvml

        pynvml.nvmlInit()
        want, total, ours = set(pids), 0, False
        hs = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        for h in hs:
            for pr in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                if pr.pid in want:
                    ours = True
                    total += pr.usedGpuMemory or 0
        if ours or MEMORY_METHOD["vram"] == "process" and not _sandboxed():
            return total
        # None of the driver's processes is ours (a sandbox's PIDs are not the host's, which NVML reports): the
        # devices' used memory. The bench is the only GPU user in its container, so the change over a run is the
        # loader's.
        MEMORY_METHOD["vram"] = "device"
        return sum(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in hs)
    except Exception:  # noqa: BLE001 (no NVML: report nothing rather than fail the bench)
        return 0


def _gpu_name() -> str | None:
    """GPU 0's name (NVML), for the results."""
    try:
        import pynvml

        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
        return n.decode() if isinstance(n, bytes) else n
    except Exception:  # noqa: BLE001
        return None


def _cpu_seconds(pids) -> float:
    """utime + stime of the processes (all their threads) plus cutime + cstime (the children they have reaped),
    seconds: a DataLoader worker that exits inside a measured block moves its CPU time to its parent's cutime,
    so a block whose workers shut down before it ends still counts them."""
    tick, total = os.sysconf("SC_CLK_TCK"), 0.0
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            total += sum(int(fields[i]) for i in (11, 12, 13, 14)) / tick
        except OSError:
            pass
    return total


def _machine_busy_seconds() -> float:
    """CPU seconds the whole machine (or sandbox) has spent busy: /proc/stat's first line minus idle and iowait.
    On a dedicated box this cross-checks the process-tree figure (sandboxes differ in per-process accounting)."""
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
    except (OSError, ValueError):
        return float("nan")
    return (sum(v[:8]) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")


class Usage:
    """What a loader used while it ran: CPU cores (process tree CPU time / wall time, out of
    os.cpu_count()), and from NVML the GPU's SM busy %, NVDEC / NVJPG busy % and host -> GPU PCIe
    rate, sampled every `period` s (means over the run)."""

    def __init__(self, period: float = 0.1):
        self.period, self.samples = period, []
        self._stop = threading.Event()

    def __enter__(self):
        try:
            import pynvml

            pynvml.nvmlInit()
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nv = pynvml
        except Exception:  # noqa: BLE001 (no NVML: CPU only)
            self._nv = None
        self._cpu0, self._t0 = _cpu_seconds(_tree(os.getpid())), time.perf_counter()
        self._sys0 = _machine_busy_seconds()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        nv = self._nv
        while not self._stop.wait(self.period):
            if nv is None:
                continue
            row = {}
            for k, f in (("sm", lambda: nv.nvmlDeviceGetUtilizationRates(self._h).gpu),
                         ("nvdec", lambda: nv.nvmlDeviceGetDecoderUtilization(self._h)[0]),
                         ("nvjpg", lambda: nv.nvmlDeviceGetJpgUtilization(self._h)[0]),
                         ("pcie_rx", lambda: nv.nvmlDeviceGetPcieThroughput(self._h, nv.NVML_PCIE_UTIL_RX_BYTES) / 1e6)):
                try:
                    row[k] = float(f())
                except Exception:  # noqa: BLE001 (not on this GPU / driver)
                    pass
            self.samples.append(row)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.wall = time.perf_counter() - self._t0
        self.cores = (_cpu_seconds(_tree(os.getpid())) - self._cpu0) / max(self.wall, 1e-9)
        self.machine_cores = (_machine_busy_seconds() - self._sys0) / max(self.wall, 1e-9)

    def mean(self, k):
        v = [r[k] for r in self.samples if k in r]
        return sum(v) / len(v) if v else float("nan")

    def line(self) -> str:
        s = f"CPU {self.cores:4.1f} of {os.cpu_count()} cores (machine {self.machine_cores:4.1f})"
        if self.samples:
            s += (f", GPU SM {self.mean('sm'):3.0f}%, NVDEC {self.mean('nvdec'):3.0f}%, "
                  f"NVJPG {self.mean('nvjpg'):3.0f}%, PCIe H2D {self.mean('pcie_rx'):4.1f} GB/s")
        return s


PROFILE_ONLY = os.environ.get("ZOO_PROFILE_ONLY") == "1"  # (scripts only: skip compare + the original loader's sweeps)


class Memory:
    """Peak host RAM (PSS over this process tree) and GPU memory while a loader runs, sampled every
    `period` s, also as the increase over the moment it started (the interpreter, libraries and
    CUDA context are there for every loader)."""

    def __init__(self, period: float = 0.2):
        self.period, self.ram, self.vram, self.ram0, self.vram0 = period, 0, 0, 0, 0
        self._stop = threading.Event()

    def __enter__(self):
        pids = _tree(os.getpid())
        self.ram0, self.vram0 = _pss_bytes(pids), _gpu_bytes(pids)
        self.ram, self.vram = self.ram0, self.vram0
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.wait(self.period):
            pids = _tree(os.getpid())
            self.ram = max(self.ram, _pss_bytes(pids))
            self.vram = max(self.vram, _gpu_bytes(pids))

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


#: ZOO_QUICK=1 (zoo/run.py --quick): shorter runs, for machines paid by the hour. It also leaves out the "forebay tuned"
#: row of an entry that has a primed row, which is tuned too.
QUICK = os.environ.get("ZOO_QUICK") == "1"

#: A run measures for this many seconds and at least MIN_BATCHES batches, whichever ends later. A count of batches
#: alone is not a steady state: 100 batches of 64 are 0.1 s of a loader at 60k samples/s, less than what the loaders
#: hold ready when the clock starts.
MEASURE_S = 8.0 if QUICK else 20.0
#: The warm-up lasts at least `warm` batches and MIN_WARM_S seconds, or WARM_S seconds.
WARM_S = 5.0 if QUICK else 10.0
MIN_WARM_S = 1.5 if QUICK else 3.0
#: `best_loader`: seconds per setting, then how many of the best are timed again, and for how long.
SWEEP_S = 2.5 if QUICK else 10.0
FINALISTS, FINAL_S = (2, 5.0) if QUICK else (3, 20.0)
MIN_BATCHES = 10


def rate(make, warm: int = 10, mem: Memory | None = None, stats: dict | None = None,
         seconds: float | None = None) -> float:
    """samples/s of the iterator `make()` yields: batches of anything with a sample count
    (`len(first tensor)`); the iterator is closed after. Warm-up: `warm` batches and MIN_WARM_S seconds, or WARM_S
    seconds; then `seconds` (default MEASURE_S), and at least MIN_BATCHES batches. `mem`: a Memory
    sampling while it runs; `stats["ttfb_s"]`: seconds from make() to the first batch (worker start-up, index
    loading, kernel compiles: what a training job waits before its first step); `stats["batches"]`: batches timed."""
    import torch

    if mem is not None:
        with mem:
            return rate(make, warm, stats=stats, seconds=seconds)
    limit = MEASURE_S if seconds is None else seconds
    t_start = time.perf_counter()
    it = iter(make())
    n, t0, timed, first = 0, None, 0, None
    for i, b in enumerate(it):
        now = time.perf_counter()
        if i == 0 and stats is not None:
            stats["ttfb_s"] = now - t_start
        if first is None:
            first = now
        if t0 is None and i > 0 and ((i >= warm and now - first >= MIN_WARM_S) or now - t_start >= WARM_S):
            torch.cuda.synchronize()
            t0, n = time.perf_counter(), 0
        elif t0 is not None and timed >= MIN_BATCHES and now - t0 >= limit:
            break
        if t0 is not None:
            timed += 1
            n += _count(b)
        _check(b)
    if stats is not None:
        stats["batches"] = timed
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if hasattr(it, "close"):
        it.close()
    del it, b
    import gc

    gc.collect()  # free the loader's device buffers before the next one starts (8 GB GPUs)
    torch.cuda.empty_cache()
    if hasattr(torch._C, "_host_emptyCache"):  # (torch keeps pinned batches: they would take the next loader's memory)
        torch._C._host_emptyCache()
    return n / dt


def _check(b):
    """A loader that fails items must not post a rate (forebay substitutes failed items)."""
    if isinstance(b, tuple) and len(b) == 2 and isinstance(b[0], int):
        b = b[1]
    f = b.get("failures", 0) if isinstance(b, dict) else 0
    if f:
        raise RuntimeError(f"bench: {f} failed items in a batch: the loader is broken, no rate")


def _count(b) -> int:
    import torch

    if isinstance(b, tuple) and len(b) == 2 and isinstance(b[0], int):  # forebay (step, batch)
        b = b[1]
    vals = b.values() if isinstance(b, dict) else b
    return next(len(v) for v in vals if isinstance(v, torch.Tensor))


def best_workers(make_for, options=(4, 8, 12), warm: int = 8):
    """The original loader's best num_workers (one short run each): (workers, samples/s)."""
    if PROFILE_ONLY:
        return options[0], float("nan")
    rs = {w: rate(lambda: make_for(w), warm, seconds=MEASURE_S / 2) for w in options}
    w = max(rs, key=rs.get)
    print("  original num_workers sweep: " + ", ".join(f"{k}: {v:.0f}/s" for k, v in rs.items()))
    return w, rs[w]


#: The rows of every entry, in order. Upstream default: the project's own loader and choices. Optimized torch: the same
#: batch from the fastest loader we could write with torch and ordinary libraries. Both get their machine settings
#: (workers, prefetch) from `best_loader`'s sweep. An entry may add rows of its own after these.
UPSTREAM, OPTIMIZED = "upstream default", "optimized torch"
DEFAULT, TUNED, PRIMED = "forebay default", "forebay tuned", "forebay primed"
TIERS = (UPSTREAM, OPTIMIZED, DEFAULT, TUNED, PRIMED)


def cores() -> int:
    """CPUs this process may use: its affinity, within its cgroup's quota."""
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):  # (no quota, or not a container)
        pass
    return n


def _loader_room() -> tuple[float, float]:
    """(GB of memory, GB of /dev/shm) that a torch loader may fill: part of what is available, within the cgroup's
    limit."""
    avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
    try:
        path = open("/proc/self/cgroup").read().strip().rsplit("::", 1)[1]
        avail = min(avail, int(open(f"/sys/fs/cgroup{path}/memory.max").read()))
    except (OSError, ValueError, IndexError):  # (no limit)
        pass
    shm = os.statvfs("/dev/shm")
    return 0.85 * avail / 2**30, 0.8 * shm.f_bavail * shm.f_frsize / 2**30


def _machine() -> str:
    """What a torch loader's best settings depend on: the processor, the cores this process may use, and torch."""
    import torch

    cpu = "unknown processor"
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return f"{cpu}, {cores()} cores, torch {torch.__version__}"


#: The file beside each bench.py with the workers and prefetch `best_loader` found, by machine. It is committed.
WORKERS = "workers.json"


def _workers() -> tuple[dict, str, str]:
    """(the running entry's WORKERS file, this machine's name in it, a digest of the code of its torch loaders)."""
    entry = os.path.dirname(os.path.abspath(sys.argv[0]))
    h = hashlib.sha256()
    for name in sorted(os.listdir(entry)):
        if name == "bench.py" or (name.startswith("reference") and name.endswith(".py")):
            with open(os.path.join(entry, name), "rb") as f:
                h.update(name.encode() + b"\0" + f.read())
    machine = _machine()
    for path in (_workers_out(), os.path.join(entry, WORKERS)):
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f), machine, h.hexdigest()[:16]
    return {}, machine, h.hexdigest()[:16]


def _workers_out() -> str:
    """Where to write the running entry's WORKERS: beside it, or in ZOO_WORKERS_OUT (Modal, whose copy is thrown away)."""
    entry = os.path.dirname(os.path.abspath(sys.argv[0]))
    out = os.environ.get("ZOO_WORKERS_OUT")
    return os.path.join(out, f"{os.path.basename(entry)}.{WORKERS}") if out else os.path.join(entry, WORKERS)


def _saved_workers(name: str) -> tuple[int, int] | None:
    """The (workers, prefetch) found for row `name` on this machine with the same code (ZOO_RESWEEP=1: none)."""
    if os.environ.get("ZOO_RESWEEP") == "1":
        return None
    found, machine, code = _workers()
    row = found.get(machine, {}).get(name)
    return (row["num_workers"], row["prefetch_factor"]) if row and row["code"] == code else None


def _save_workers(name: str, workers: int, prefetch: int) -> None:
    found, machine, code = _workers()
    found.setdefault(machine, {})[name] = dict(num_workers=workers, prefetch_factor=prefetch, code=code)
    path = _workers_out()
    with open(path + ".tmp", "w") as f:
        json.dump(found, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(path + ".tmp", path)


def best_loader(name: str, make_for, prefetch=(2, 4), batch_gb: float = 0.0, warm: int = 8,
                own: tuple | None = None):
    """Tune a torch loader's machine settings: (make, settings) of the fastest `make_for(workers, prefetch)`.

    Workers: a third, two thirds and all of the cores, then on past whichever end is best (at most twice the
    cores); then the other `prefetch` factors at that count. `batch_gb`: the size of one batch, for loaders whose
    batches are large: settings that would not fit in memory are not tried. `own`: the project's own (workers,
    prefetch), always tried, so that the row is not slower than the project's defaults.

    The result is kept in the entry's WORKERS and used again on the same kind of machine until the entry's code changes."""
    saved = None if PROFILE_ONLY else _saved_workers(name)
    if saved:
        print(f"  {name}: workers, prefetch {saved}, found earlier on this kind of machine")
        return lambda: make_for(*saved), dict(num_workers=saved[0], prefetch_factor=saved[1])
    n, (ram, shm) = cores(), _loader_room()
    rates: dict[tuple[int, int], float] = {}

    def fits(w, p):
        # (a worker has `p` finished batches in shared memory, the one it is making, and its own interpreter)
        need = w * ((p + 1) * batch_gb + 0.5) if batch_gb else 0
        return w <= 2 * n and need <= ram and w * (p + 1) * batch_gb <= shm

    def run(w, p):
        if (w, p) not in rates and ((w, p) == own or fits(w, p)):
            rates[w, p] = rate(lambda: make_for(w, p), warm, seconds=SWEEP_S)

    p0 = prefetch[0]
    start = sorted({max(1, round(n * k / 3)) for k in (1, 2, 3)})
    start = [w for w in start if fits(w, p0)] or [max([w for w in range(1, n) if fits(w, p0)], default=1)]
    if PROFILE_ONLY:
        return lambda: make_for(start[-1], p0), {}
    for w in start:
        run(w, p0)
    if own:
        run(*own)
    while True:
        best, tried = max(rates, key=rates.get)[0], [w for w, _ in rates]
        step = max(best + 1, round(best * 4 / 3)) if best == max(tried) else best // 2 if best == min(tried) else 0
        before = len(rates)
        if step:
            run(step, p0)
        if len(rates) == before:
            break
    for p in prefetch[1:]:
        run(best, p)
    # (short runs are noisy, most of all with more workers than cores: the best few are timed again, for longer)
    finals = {k: rate(lambda: make_for(*k), warm, seconds=FINAL_S)
              for k in sorted(rates, key=rates.get, reverse=True)[:FINALISTS]}
    w, p = max(finals, key=finals.get)
    _save_workers(name, w, p)
    print(f"  {name}: sweep (workers, prefetch): " + ", ".join(f"{k}: {v:.1f}/s" for k, v in rates.items()))
    print("    the best again: " + ", ".join(f"{k}: {v:.1f}/s" for k, v in finals.items()))
    return lambda: make_for(w, p), dict(num_workers=w, prefetch_factor=p)


class Later:
    """A row of `compare` that is made only if it runs: `make()` returns the loader's make function."""

    def __init__(self, make):
        self.make = make


def compare(entry: str, loaders: dict, repeats: int = 3, warm: int = 10, settings: dict | None = None,
            missing: dict | None = None):
    """loaders: name -> make(); prints and returns {name: median samples/s} (+ JSON line ZOOBENCH). `settings`: the
    chosen settings per row; `missing`: why a row of TIERS does not apply to the entry."""
    if PROFILE_ONLY:
        return {}
    if QUICK and TUNED in loaders and PRIMED in loaders:
        del loaders[TUNED]
        missing = {**(missing or {}), TUNED: "left out of a quick run: the primed row is tuned too"}
    loaders = {k: make.make() if isinstance(make, Later) else make for k, make in loaders.items()}
    cold, mems = {}, {}
    # Warm caches / compile once (its first batch: the cold start). Memory is sampled in this pass alone: reading the
    # maps of a loader's worker processes slows them (by a third where each maps a large file).
    for k, make in loaders.items():
        m, st = Memory(), {}
        rate(make, warm, mem=m, stats=st, seconds=MEASURE_S / 4)
        cold[k], mems[k] = st.get("ttfb_s", float("nan")), [m]
    runs = {k: [] for k in loaders}
    ttfb = {k: [] for k in loaders}
    for _ in range(repeats):
        for k, make in loaders.items():
            st = {}
            runs[k].append(rate(make, warm, stats=st))
            ttfb[k].append(st.get("ttfb_s", float("nan")))
    med = {k: float(np.median(v)) for k, v in runs.items()}
    gb = lambda x: x / 2**30  # noqa: E731
    # Per loader: the peak, and the peak increase over the moment its run started.
    mem = {k: dict(ram_gb=gb(max(m.ram for m in ms)), ram_added_gb=gb(max(m.ram - m.ram0 for m in ms)),
                   vram_gb=gb(max(m.vram for m in ms)), vram_added_gb=gb(max(m.vram - m.vram0 for m in ms)))
           for k, ms in mems.items()}
    base = med[next(iter(med))]
    for k, v in med.items():
        print(f"  {k:28s} {v:9.0f} samples/s  x{v / base:5.2f}  runs {np.round(runs[k]).astype(int).tolist()}")
    for k, m in mem.items():
        print(f"  {k:28s} RAM peak {m['ram_gb']:5.1f} GB (+{m['ram_added_gb']:4.1f} by the loader), "
              f"VRAM peak {m['vram_gb']:4.1f} GB (+{m['vram_added_gb']:4.1f})")
    first = {k: dict(cold_s=cold[k], warm_s=float(np.median(v))) for k, v in ttfb.items()}
    for k, f in first.items():
        print(f"  {k:28s} first batch {f['cold_s']:6.2f} s cold (first run in the process), "
              f"{f['warm_s']:6.2f} s warm (median)")
    for k, why in (missing or {}).items():
        print(f"  {k:28s} not applicable: {why}")
    print("ZOOBENCH " + json.dumps({"entry": entry, "samples_per_s": med, "settings": settings or {},
                                    "missing": missing or {}, "runs": runs, "memory": mem,
                                    "first_batch": first, "cpus": os.cpu_count(),
                                    "memory_method": dict(MEMORY_METHOD), "gpu": _gpu_name()}))
    return med


#: Why a bench leaves out its NVDEC rows on a machine without NVDEC.
NO_NVDEC = "this machine has no NVDEC: every video row decodes on the CPU"


def has_nvdec() -> bool:
    """Whether the driver's NVDEC library loads here (a cloud GPU's container may lack it)."""
    from forebay import _forebay

    return _forebay.nvdec_load_error() is None


def tuned(pipe, device: str = "cuda:0"):
    """`pipe` with the tuning `forebay.tune` measures for it on `device`, where the bench runs it.

    The zoo's loaders return pipelines without an output device, and every bench delivers them with
    `to_torch("cuda:0")`. Tuning the device-less pipeline measures the CPU path instead (CPU decode workers sized to
    the loader's threads, transforms on the CPU), and its choices then oversubscribe the GPU path: on an 8-core T4,
    lerobot_pusht's tuned video.cpu_decoders=8 ran 25% slower than the defaults."""
    import forebay

    rep = forebay.tune(pipe.to_torch(device), batches=30)  # (each trial still lasts at least tune's 3 s)
    print(f"  tuned: {rep.tuning}")
    return pipe.tuned(rep.tuning)


def primed(pipe, out: str, tune: bool = True, device: str = "cuda:0", **kw):
    """`pipe` on a primed dataset of its data for it (prime_for into `out`, reused when present), tuned for
    this machine (forebay.tune) when `tune`. It is primed with its output on `device`, where the bench runs it (see
    `tuned`)."""
    from forebay.priming import prime_for, primed_pipeline

    pipe = pipe.to_torch(device)
    if os.path.exists(os.path.join(out, "_forebay")):
        p = primed_pipeline(pipe, out)
    else:
        rep = prime_for(pipe, out, **kw)
        for note in rep.notes:
            print(f"  prime: {note}")
        p = rep.pipeline
    if p._prime_plan is not None:
        from forebay.priming import describe_prime_plan

        print("  prime " + describe_prime_plan(p._prime_plan))
    if tune:
        p = tuned(p)
    return p


def profile(entry: str, name: str, pipe, batches: int = 60, warm: int = 8, out_dir: str | None = None,
            min_s: float = 3.0):
    """Run `pipe` for `batches` under forebay.trace and report where the time goes: the consumer's
    wait on the loader, the top spans by total time (per thread kind), and explain()'s findings.
    The trace (Chrome JSON, ui.perfetto.dev) is kept in out_dir."""
    import collections

    import torch

    import forebay

    out_dir = out_dir or os.path.join(os.path.expanduser("~"), ".cache", "claude-scratch", "traces")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{entry}-{name.split()[0]}-{name.split()[1] if len(name.split()) > 1 else ''}.json")
    dev = getattr(pipe, "_device", None) or 0  # (a pipeline with no output call: GPU 0)
    p = pipe.to_torch(f"cuda:{dev}") if hasattr(pipe, "to_torch") else pipe
    it = p.steps()
    for i, _ in enumerate(it):
        if i == warm:
            break
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    use = Usage()
    with use, forebay.trace(path):
        n = 0
        for i, (_, b) in enumerate(it):
            n += _count(b)
            if i + 1 >= batches and time.perf_counter() - t0 >= min_s:
                break
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    try:
        findings = p.explain().as_dict()
    except Exception as e:  # (the trace summary is still useful)
        findings = [f"explain failed: {type(e).__name__}: {e}"]
    it.close()
    ev = json.load(open(path))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    tot = collections.Counter()
    cnt = collections.Counter()
    for e in ev:
        if e.get("ph") == "X":
            tot[e["name"]] += e.get("dur", 0) / 1e6
            cnt[e["name"]] += 1
    wait = tot.get("python.wait", 0.0)
    print(f"  profile {name}: {n / dt:.0f} samples/s traced; consumer waited {100 * wait / dt:.0f}% of {dt:.1f} s")
    print(f"    resources: {use.line()}")
    print("ZOOPROFILE " + json.dumps({"entry": entry, "name": name, "rate": n / dt, "wait": wait / dt,
                                     "cores": use.cores, "sm": use.mean("sm"), "nvdec": use.mean("nvdec"),
                                     "nvjpg": use.mean("nvjpg"), "pcie_rx_gbs": use.mean("pcie_rx")}))
    for k, v in tot.most_common(8):
        print(f"    {k:28s} {v:8.2f} s total  {cnt[k]:7d} spans  {1e3 * v / max(cnt[k], 1):7.2f} ms each")
    if isinstance(findings, dict):
        for line in (findings.get("summary") or [])[:6] if isinstance(findings.get("summary"), list) else \
                [findings.get("summary")] if findings.get("summary") else []:
            print(f"    explain summary: {line}")
        for f in findings.get("findings", [])[:5]:
            print(f"    explain: [{f.get('kind', '')}] {f.get('title', '')} -- {f.get('why', '')} => {f.get('do', '')}"
                  f" (gain {f.get('gain', 0):.2f})")
    else:
        for f in (findings or [])[:4]:
            print(f"    explain: {f}")
    print(f"    trace: {path}")
    gc.collect()
    torch.cuda.empty_cache()
    return tot, findings


def source_paths(uri, column="image"):
    """Each row's source file of a forebay.index.table dataset (manifest object keys: relative to the
    dataset, or to the root), for original loaders that read the same files."""
    import numpy as np

    import forebay
    from forebay import _table
    from forebay._manifest import read_rows

    rows = read_rows(os.path.join(uri, "_forebay"), None)
    keys = _table.tolist(_table.read(os.path.join(forebay.Dataset(uri).manifest_path(), "objects.arrow"))["path"])
    out = []
    for o in np.asarray(rows[f"{column}_object"]).tolist():
        p = keys[int(o)]
        if not os.path.isabs(p):
            p = os.path.join(uri, p) if os.path.exists(os.path.join(uri, p)) else "/" + p
        out.append(p)
    return out


def warm(*dirs, max_share: float = 0.4):
    """Read `dirs` into the page cache so every loader in compare() starts equally warm (whatever
    ran before evicted them: RAFT's as-is rate read 179 vs 547 /s with its flow files 59% vs fully
    cached). Skipped (and said so) when the data would not fit in `max_share` of available RAM."""
    import subprocess

    size = sum(os.path.getsize(os.path.join(r, f)) for d in dirs for r, _, fs in os.walk(d) for f in fs)
    avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
    if size > max_share * avail:
        print(f"  warm: {size / 1e9:.1f} GB does not fit in {max_share:.0%} of {avail / 1e9:.1f} GB available: "
              "loaders read partly from disk")
        return False
    for d in dirs:
        subprocess.run(f"find {d!r} -type f -print0 | xargs -0 -P 8 -n 64 cat > /dev/null", shell=True, check=True)
    print(f"  warm: {size / 1e9:.1f} GB in the page cache")
    return True
