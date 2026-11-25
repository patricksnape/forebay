"""What a measurement used: CPU cores, RAM, VRAM, GPU / decoder / memory-controller load and PCIe
traffic, sampled over the whole process tree (loader worker processes included) while it runs.

    s = Sampler(); ...  s.start()  # measured window  ...  usage = s.stop()

usage: cpu_cores (mean user+sys cores of the tree), rss_peak_gb (tree, peak), vram_peak_gb (the
tree's processes on the GPU, NVML), gpu_util / dec_util / mem_util (mean %, device-wide), pcie_rx_gbps
(mean host -> device), disk_read_gbps (device-wide: a warm run reads ~0), plus the background: load average at start and other processes' VRAM on the
GPU (device-wide numbers include them; a busy neighbour explains a noisy run).
"""
import os
import threading
import time

import psutil


class Sampler:
    def __init__(self, interval: float = 0.1, device: int = 0):
        self.interval, self.device = interval, device
        self._stop = threading.Event()
        self._samples = []
        self._cpu = {}  # pid -> last (user + sys) seen
        self._cpu_total = 0.0
        self._nv = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(device)
        except Exception:  # noqa: BLE001 (no NVML: CPU / RAM only)
            self._nv = None

    def _tree(self):
        me = psutil.Process(os.getpid())
        try:
            return [me] + me.children(recursive=True)
        except psutil.Error:
            return [me]

    def _cpu_delta(self, procs):
        d = 0.0
        for p in procs:
            try:
                t = p.cpu_times()
                c = t.user + t.system + getattr(t, "children_user", 0) * 0  # children reaped later are lost
            except psutil.Error:
                continue
            d += c - self._cpu.get(p.pid, c)
            self._cpu[p.pid] = c
        return d

    def _gpu(self, pids):
        nv, h = self._nv, self._h
        out = {}
        try:
            u = nv.nvmlDeviceGetUtilizationRates(h)
            out["gpu"], out["mem"] = u.gpu, u.memory
            out["dec"] = nv.nvmlDeviceGetDecoderUtilization(h)[0]
            out["rx"] = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES) * 1024 / 1e9  # KB/s -> GB/s
        except Exception:  # noqa: BLE001
            pass
        try:
            ours = other = 0
            for p in nv.nvmlDeviceGetComputeRunningProcesses(h):
                m = p.usedGpuMemory or 0
                if p.pid in pids:
                    ours += m
                else:
                    other += m
            out["vram"], out["vram_other"] = ours / 1e9, other / 1e9
        except Exception:  # noqa: BLE001
            pass
        return out

    def _loop(self):
        last = time.monotonic()
        disk = psutil.disk_io_counters().read_bytes
        while not self._stop.wait(self.interval):
            procs = self._tree()
            pids = {p.pid for p in procs}
            now = time.monotonic()
            cpu = self._cpu_delta(procs)
            rss = 0
            for p in procs:
                try:
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            d = psutil.disk_io_counters().read_bytes
            # Device-wide disk reads: data that should be warm but is not (page-cache misses).
            s = {"t": now, "cores": cpu / max(now - last, 1e-9), "rss": rss / 1e9,
                 "disk": (d - disk) / max(now - last, 1e-9) / 1e9}
            disk = d
            if self._nv is not None:
                s.update(self._gpu(pids))
            self._samples.append(s)
            last = now

    def start(self):
        self._load = os.getloadavg()[0]
        procs = self._tree()
        self._cpu_delta(procs)  # baseline
        self._samples.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def stop(self, since: float | None = None) -> dict:
        """Usage: means over samples taken at or after `since` (time.monotonic(); e.g. the end of a
        warm-up), peaks (RAM, VRAM) over the whole run since start()."""
        self._stop.set()
        self._th.join()
        alls = self._samples[1:] or self._samples  # the first interval straddles start()
        s = [x for x in alls if since is None or x["t"] >= since] or alls
        mean = lambda k: sum(x[k] for x in s if k in x) / max(1, sum(1 for x in s if k in x))  # noqa: E731
        peak = lambda k: max((x[k] for x in alls if k in x), default=0.0)  # noqa: E731
        u = {"cpu_cores": mean("cores"), "rss_peak_gb": peak("rss"), "disk_read_gbps": mean("disk"),
             "load_avg_start": self._load,
             "samples": len(s)}
        if self._nv is not None:
            u.update(gpu_util=mean("gpu"), dec_util=mean("dec"), mem_util=mean("mem"), pcie_rx_gbps=mean("rx"),
                     vram_peak_gb=peak("vram"), vram_other_gb=peak("vram_other"))
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in u.items()}


def machine_quiet(seconds: float = 3.0) -> dict:
    """Background load before measuring, while this harness is idle: GPU utilisation (NVML,
    sampled), other processes holding > 256 MiB on the GPU, and CPU cores busy system-wide over the
    window (not the load average: it decays over minutes and counts the previous benchmark).
    Quiet: GPU <= 10% and <= 1.5 cores busy."""
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    psutil.cpu_percent(None)
    util = []
    t = time.monotonic()
    while time.monotonic() - t < seconds:
        util.append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        time.sleep(0.2)
    busy = psutil.cpu_percent(None) / 100 * (os.cpu_count() or 1)
    others = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h) if (p.usedGpuMemory or 0) > 256 << 20]
    g = sum(util) / len(util)
    return {"quiet": g <= 10 and busy <= 1.5, "gpu_util": g, "cpu_busy": busy, "load": os.getloadavg()[0],
            "others": len(others)}


def _files(d):
    for root, _, files in os.walk(d, followlinks=True):
        for f in files:
            yield os.path.join(root, f)


def make_resident(paths, others=()) -> float:
    """Page-cache only `paths` (files or directories) of this harness's data: drop the cache of
    `others` (posix_fadvise DONTNEED on our own files), read `paths` twice (one pass of a set near the
    cache's size lands on the inactive list and evicts itself), return the share resident (fincore;
    -1 if unavailable)."""
    import subprocess

    def expand(xs):
        for x in xs:
            if os.path.isdir(x):
                yield from _files(x)
            elif os.path.isfile(x):
                yield x

    keep = set(expand(paths))
    for f in expand(others):
        if f in keep:
            continue
        try:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
    for _ in range(2):
        for f in keep:
            with open(f, "rb") as fh:
                while fh.read(16 << 20):
                    pass
    res = tot = 0
    for f in keep:
        try:
            out = subprocess.run(["fincore", "-b", "-n", "-o", "RES,SIZE", f], capture_output=True, text=True).stdout.split()
            res, tot = res + int(out[0]), tot + int(out[1])
        except (OSError, ValueError, IndexError):
            return -1.0
    return res / max(tot, 1)
