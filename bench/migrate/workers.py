"""A torch DataLoader with worker processes against forebay on the same training input: throughput and the
consumer's wait at each worker count, memory across the process tree, whether the batches depend on the worker
count, and what a mid-epoch resume costs.

Two workloads, each a zoo entry's original loader next to its forebay version:

  image  zoo/image_cls_timm without Mixup: ImageNet-500/100's train folder (14,959 JPEGs, at most 500 px), timm's
         training transform (RandomResizedCrop 224 bicubic, flip, RandAugment m9 mstd0.5, Normalize, RandomErasing
         0.25 pixel) in an ImageFolder, batches of 256. The model step is a ResNet-18 (channels_last, fp16 autocast,
         SGD).
  mnist  zoo/mnist_from_loader: PyTorch's MNIST example (torchvision's MNIST, ToTensor + Normalize, batches of 64)
         against forebay on the dataset from_loader wrote. The model step is the example's network (Adadelta).

The torch loader runs as the zoo's bench runs it: shuffled, pinned, `persistent_workers=True`, with
`prefetch_factor` (4 for image, as zoo/image_cls_timm/bench.py; the default 2 for mnist) only when there are
workers. The process start method is Linux's default, fork. forebay runs with its default tuning, and with
`forebay.tuning.Loader(threads=n)` for the thread sweep.

Modes, one configuration per process (`run`), all measured with the data in the page cache:
  data    the loader alone: time to the first batch, then a warm-up (10 batches or 10 s), then samples/s over at least
          20 s and 10 batches; the time each next() takes; peak PSS over the process tree, the machine's shared memory
          (/proc/meminfo Shmem) over its value before the loader started, pinned host memory, VRAM, and each
          process's private pages at the first batch and after one epoch (the run lasts at least one epoch).
  train   the same, with a training step on every batch (loss.item() each step, as a loop that logs the loss):
          samples/s end to end, and the wait in next() as the step sees it. image's torch loader has epochs of 50 passes
          over the images: a DataLoader's queue drains at the end of an epoch, which 58 batches would count far more
          often than a full-size dataset does.
  model   the training step alone on one batch already on the GPU: the ceiling.
  order   the first 3 batches: each sample's index and a digest of its tensor; `--keyed` seeds Python's, NumPy's
          and torch's generators in __getitem__ from (seed, index), the reference with draws keyed by sample.
  resume  an uninterrupted run of K + 4 batches, then a run interrupted after K batches and resumed in a new loader:
          checkpoint bytes, save time, time from making the resumed loader to its first batch, and whether the 4
          batches after the interruption equal the uninterrupted run's. torch: `replay` (a new DataLoader with the
          same seed, iterated past K batches) or `stateful` (torchdata's StatefulDataLoader state_dict); forebay:
          Pipeline.state_dict.
  prepare forebay's one-time preparation: image, forebay.index.files of the folder in place; mnist,
          forebay.ingest.from_loader of torchvision's dataset. Seconds.

  python bench/migrate/workers.py sweep image   # every configuration, 3 repeats back to back: results/image.jsonl
  python bench/migrate/workers.py report image  # the tables, medians and spread (min to max)

Run it in a memory-capped unit (eight image workers hold several GB of shared memory):
  systemd-run --user --unit=fb-mig-bench -p MemoryMax=14G -p MemorySwapMax=2G --collect --wait \\
      bash -c "python bench/migrate/workers.py sweep image > image.log 2>&1"
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import multiprocessing
import os
import random
import resource
import statistics
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ZOO = os.path.join(HERE, "..", "..", "zoo")
sys.path.insert(0, ZOO)
import _bench  # noqa: E402
import entries  # noqa: E402

ROOT = entries.DEFAULT_ROOT
RESULTS = os.path.join(ROOT, "migrate-bench")
WARM_S, MEASURE_S, MIN_BATCHES = 10.0, 20.0, 10
SEED = 0


class Workload:
    def __init__(self, name: str):
        self.name = name
        if name == "image":
            self.folder = os.path.join(ROOT, "datasets/in500/train/folder")
            self.index = os.path.join(ROOT, "datasets/zoo/in500-index")
            self.batch, self.prefetch, self.drop_last, self.n = 256, 4, True, 14959
            self.interrupt = 20
            self.train_repeat = 50
            self.data_dirs = [self.folder]
        else:
            self.root = os.path.join(ROOT, "datasets/zoo/mnist")
            self.index = os.path.join(ROOT, "datasets/zoo/mnist-forebay")
            self.batch, self.prefetch, self.drop_last, self.n = 64, 2, False, 60000
            self.interrupt = 300
            self.train_repeat = 1
            self.data_dirs = [self.root, self.index]

    @property
    def steps_per_epoch(self) -> int:
        return self.n // self.batch if self.drop_last else -(-self.n // self.batch)


# ---------------------------------------------------------------------------------------------- the torch loaders


class Indexed:
    """A map-style dataset that also returns each sample's index; `keyed` seeds the global generators from
    (seed, index) before the sample is made, so its random draws do not depend on the worker that makes it. An epoch
    is `repeat` passes over the samples."""

    def __init__(self, ds, keyed: bool, repeat: int = 1):
        self.ds, self.keyed, self.repeat = ds, keyed, repeat

    def __len__(self):
        return len(self.ds) * self.repeat

    def __getitem__(self, i):
        i %= len(self.ds)
        if self.keyed:
            import torch

            key = int.from_bytes(hashlib.sha256(f"{SEED}:{i}".encode()).digest()[:8], "little") >> 1
            random.seed(key)
            np.random.seed(key % 2**32)
            torch.manual_seed(key)
        x, y = self.ds[i]
        return x, y, i


def torch_dataset(w: Workload, keyed: bool = False, repeat: int = 1):
    if w.name == "image":
        sys.path.insert(0, os.path.join(ZOO, "image_cls_timm"))
        import reference
        from torchvision.datasets import ImageFolder

        return Indexed(ImageFolder(w.folder, reference.transform()), keyed, repeat)
    sys.path.insert(0, os.path.join(ZOO, "mnist_from_loader"))
    import reference

    return Indexed(reference.dataset(w.root), keyed, repeat)


def torch_loader(w: Workload, workers: int, keyed: bool = False, stateful: bool = False, repeat: int = 1):
    """The reference DataLoader, with the global generators seeded as a training script seeds them at start."""
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    g = torch.Generator()
    g.manual_seed(SEED)
    kw = dict(batch_size=w.batch, shuffle=True, generator=g, pin_memory=True, drop_last=w.drop_last)
    if workers > 0:
        kw.update(num_workers=workers, persistent_workers=True, prefetch_factor=w.prefetch)
    if stateful:
        from torchdata.stateful_dataloader import StatefulDataLoader

        return StatefulDataLoader(torch_dataset(w, keyed), **kw)
    return torch.utils.data.DataLoader(torch_dataset(w, keyed, repeat), **kw)


def torch_batches(dl, epochs: bool = True):
    """(x, y, indices) on the GPU, epoch after epoch."""
    while True:
        for x, y, i in dl:
            yield x.cuda(non_blocking=True), y.cuda(non_blocking=True), i.tolist()
        if not epochs:
            return


# ---------------------------------------------------------------------------------------------- forebay


def forebay_pipeline(w: Workload, threads: int):
    import forebay

    if w.name == "image":
        sys.path.insert(0, os.path.join(ZOO, "image_cls_timm"))
        import forebay_loader

        p = forebay_loader.pipeline(w.index, batch=w.batch, num_classes=100, seed=SEED, mixup=False)
    else:
        sys.path.insert(0, os.path.join(ZOO, "mnist_from_loader"))
        import forebay_loader

        p = forebay_loader.pipeline(w.index, batch=w.batch, seed=SEED)
    tuning = forebay.Tuning() if threads == 0 else forebay.Tuning(loader=forebay.tuning.Loader(threads=threads))
    return p.to_torch("cuda:0", tuning=tuning)


def forebay_batches(pipe):
    it = pipe.steps()
    try:
        for _, b in it:
            _bench._check(b)
            yield b["image"], b["label"], b["row"].tolist()
    finally:
        it.close()


def make(w: Workload, loader: str, n: int, keyed: bool = False, repeat: int = 1):
    """(iterator of (x, y, indices), pinned host bytes callable)."""
    import torch

    if loader == "torch":
        dl = torch_loader(w, n, keyed, repeat=repeat)

        def pinned():
            return int(torch.cuda.host_memory_stats().get("allocated_bytes.peak", 0))

        return torch_batches(dl), pinned
    import forebay

    pipe = forebay_pipeline(w, n)
    pin = pipe.resources().total(forebay.resources.Place.PINNED)
    return forebay_batches(pipe), lambda: pin


# ---------------------------------------------------------------------------------------------- memory


def _rollup(pid: int) -> dict:
    out = {}
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("Pss", "Rss", "Private_Clean", "Private_Dirty", "Pss_Shmem", "Swap"):
                    out[k] = int(rest.split()[0]) * 1024
    except OSError:
        pass
    return out


def _private(pid: int) -> int:
    """Private pages, resident or swapped out (anonymous pages the process alone holds)."""
    r = _rollup(pid)
    return r.get("Private_Clean", 0) + r.get("Private_Dirty", 0) + r.get("Swap", 0)


def _shmem() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("Shmem:"):
                return int(line.split()[1]) * 1024
    return 0


class Sampler:
    """Every `period` s: PSS summed over the process tree, the machine's Shmem and the tree's VRAM; peaks kept."""

    def __init__(self, period: float = 0.25):
        self.period = period
        self.pss0, self.shm0, self.vram0 = _bench._pss_bytes(_bench._tree(os.getpid())), _shmem(), 0
        self.vram0 = _bench._gpu_bytes(_bench._tree(os.getpid()))
        self.pss, self.shm, self.vram = self.pss0, self.shm0, self.vram0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.wait(self.period):
            pids = _bench._tree(os.getpid())
            self.pss = max(self.pss, _bench._pss_bytes(pids))
            self.shm = max(self.shm, _shmem())
            self.vram = max(self.vram, _bench._gpu_bytes(pids))

    def stop(self) -> dict:
        self._stop.set()
        self._t.join()
        return dict(
            pss_peak=self.pss,
            pss_before=self.pss0,
            shm_added_peak=self.shm - self.shm0,
            vram_peak=self.vram,
            vram_before=self.vram0,
        )


def private_pages() -> dict:
    """This process's private pages and each descendant's (the DataLoader workers)."""
    me = os.getpid()
    kids = [p for p in _bench._tree(me) if p != me]
    return {"main": _private(me), "workers": [_private(p) for p in kids]}


# ---------------------------------------------------------------------------------------------- the model step


def model_step(w: Workload):
    """A training step: f(x, y) -> loss (a Python float: the step synchronises, as a loop that logs the loss)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    if w.name == "image":
        import torchvision

        net = torchvision.models.resnet18(num_classes=100).cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
        scaler = torch.amp.GradScaler()

        def step(x, y):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(net(x.contiguous(memory_format=torch.channels_last)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            return loss.item()

        return step

    class Net(torch.nn.Module):  # pytorch/examples mnist/main.py
        def __init__(self):
            super().__init__()
            self.conv1, self.conv2 = torch.nn.Conv2d(1, 32, 3, 1), torch.nn.Conv2d(32, 64, 3, 1)
            self.dropout1, self.dropout2 = torch.nn.Dropout(0.25), torch.nn.Dropout(0.5)
            self.fc1, self.fc2 = torch.nn.Linear(9216, 128), torch.nn.Linear(128, 10)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv2(F.relu(self.conv1(x)))), 2)
            x = self.fc1(torch.flatten(self.dropout1(x), 1))
            return F.log_softmax(self.fc2(self.dropout2(F.relu(x))), dim=1)

    net = Net().cuda()
    opt = torch.optim.Adadelta(net.parameters(), lr=1.0)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = F.nll_loss(net(x), y)
        loss.backward()
        opt.step()
        return loss.item()

    return step


# ---------------------------------------------------------------------------------------------- the modes


def environment() -> dict:
    import torch

    cg = open("/proc/self/cgroup").read().strip().split(":")[-1]
    try:
        mem_max = open(f"/sys/fs/cgroup{cg}/memory.max").read().strip()
    except OSError:
        mem_max = None
    return dict(
        start_method=multiprocessing.get_start_method(),
        affinity=len(os.sched_getaffinity(0)),
        cpus=os.cpu_count(),
        nofile=resource.getrlimit(resource.RLIMIT_NOFILE)[0],
        memlock=resource.getrlimit(resource.RLIMIT_MEMLOCK)[0],
        cgroup_memory_max=mem_max,
        torch=torch.__version__,
        python=sys.version.split()[0],
        gpu=_bench._gpu_name(),
    )


def pct(v: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(v), q)) if v else float("nan")


def run_timed(w: Workload, loader: str, n: int, train: bool) -> dict:
    import torch

    torch.cuda.init()
    torch.empty(1, device="cuda")
    step = model_step(w) if train else None
    gc.collect()
    sampler = Sampler()
    t_make = time.perf_counter()
    it, pinned = make(w, loader, n, repeat=w.train_repeat if train else 1)
    x, y, _ = next(it)
    ttfb = time.perf_counter() - t_make
    first_private = private_pages()
    if step:
        step(x, y)
    seen, t0, samples, waits, stop = 1, None, 0, [], None
    t_epoch_end, end_private = None, None
    while True:
        a = time.perf_counter()
        x, y, _ = next(it)
        b = time.perf_counter()
        seen += 1
        if t0 is None and (seen > 10 or b - t_make - ttfb >= WARM_S):  # warm: timing starts at this batch
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        elif t0 is not None and stop is None:
            waits.append(b - a)
            samples += len(x)
        if step:
            step(x, y)
        if seen == w.steps_per_epoch:
            end_private, t_epoch_end = private_pages(), time.perf_counter()
        if stop is None and t0 is not None and len(waits) >= MIN_BATCHES and time.perf_counter() - t0 >= MEASURE_S:
            torch.cuda.synchronize()
            stop = (time.perf_counter(), samples, list(waits))
        if stop is not None and end_private is not None:
            break
    t_stop, n_stop, w_stop = stop
    mem = sampler.stop()
    out = dict(
        samples_per_s=n_stop / (t_stop - t0),
        batches=len(w_stop),
        seconds=t_stop - t0,
        ttfb_s=ttfb,
        wait_p50_ms=1e3 * pct(w_stop, 50),
        wait_p95_ms=1e3 * pct(w_stop, 95),
        wait_p99_ms=1e3 * pct(w_stop, 99),
        wait_share=sum(w_stop) / (t_stop - t0),
        epoch_s=t_epoch_end - t_make if t_epoch_end else None,
        pinned_bytes=pinned(),
        first_private=first_private,
        epoch_private=end_private,
        **mem,
    )
    it.close()
    return out


def run_model(w: Workload) -> dict:
    import torch

    step = model_step(w)
    g = torch.Generator(device="cuda").manual_seed(SEED)
    shape = (w.batch, 3, 224, 224) if w.name == "image" else (w.batch, 1, 28, 28)
    x = torch.randn(shape, device="cuda", generator=g)
    y = torch.randint(0, 100 if w.name == "image" else 10, (w.batch,), device="cuda", generator=g)
    t = time.perf_counter()
    while time.perf_counter() - t < WARM_S / 2:
        step(x, y)
    t0, k = time.perf_counter(), 0
    while k < MIN_BATCHES or time.perf_counter() - t0 < MEASURE_S:
        step(x, y)
        k += 1
    dt = time.perf_counter() - t0
    return dict(samples_per_s=k * w.batch / dt, step_ms=1e3 * dt / k)


def digest(t) -> str:
    return hashlib.sha1(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def run_order(w: Workload, loader: str, n: int, keyed: bool, batches: int = 3) -> dict:
    it, _ = make(w, loader, n, keyed)
    idx, dig = [], []
    for _ in range(batches):
        x, y, i = next(it)
        idx.append(i)
        dig.append([digest(x[k]) for k in range(len(x))])
    it.close()
    return dict(indices=idx, digests=dig)


def _ckpt_bytes(state) -> int:
    buf = io.BytesIO()
    import torch

    torch.save(state, buf)
    return buf.tell()


def run_resume(w: Workload, loader: str, n: int, method: str, after: int = 4) -> dict:
    import torch

    torch.cuda.init()
    k = w.interrupt

    def fingerprints(gen, count):
        return [([digest(x[j]) for j in range(len(x))], i) for x, _, i in (next(gen) for _ in range(count))]

    # The uninterrupted run.
    if loader == "torch":
        dl = torch_loader(w, n, stateful=method == "stateful")
        gen = torch_batches(dl)
    else:
        pipe = forebay_pipeline(w, n)
        gen = forebay_batches(pipe)
    for _ in range(k):
        next(gen)
    want = fingerprints(gen, after)
    gen.close()
    del gen
    gc.collect()
    # The interrupted run: K batches, a checkpoint, a new loader, the next batches.
    out = {}
    if loader == "torch":
        dl = torch_loader(w, n, stateful=method == "stateful")
        it = iter(dl)
        for _ in range(k):
            next(it)
        if method == "stateful":
            t = time.perf_counter()
            state = dl.state_dict()
            out["save_s"] = time.perf_counter() - t
            out["ckpt_bytes"] = _ckpt_bytes(state)
        else:
            state, out["save_s"], out["ckpt_bytes"] = None, 0.0, 0
        del it, dl
        gc.collect()
        t = time.perf_counter()
        dl = torch_loader(w, n, stateful=method == "stateful")
        if method == "stateful":
            dl.load_state_dict(state)
        gen = torch_batches(dl)
        if method == "replay":
            for _ in range(k):
                next(gen)
        first = fingerprints(gen, 1)
        out["resume_first_batch_s"] = time.perf_counter() - t
        got = first + fingerprints(gen, after - 1)
        gen.close()
    else:
        gen = forebay_batches(pipe)
        for _ in range(k):
            next(gen)
        t = time.perf_counter()
        state = pipe.state_dict()
        out["save_s"] = time.perf_counter() - t
        out["ckpt_bytes"] = _ckpt_bytes(state)
        gen.close()
        del gen, pipe
        gc.collect()
        t = time.perf_counter()
        pipe = forebay_pipeline(w, n)
        pipe.load_state_dict(state)
        gen = forebay_batches(pipe)
        first = fingerprints(gen, 1)
        out["resume_first_batch_s"] = time.perf_counter() - t
        got = first + fingerprints(gen, after - 1)
        gen.close()
    out["order_equal"] = [a[1] == b[1] for a, b in zip(want, got)]
    out["pixels_equal"] = [a[0] == b[0] for a, b in zip(want, got)]
    out["interrupt_at"] = k
    return out


def run_prepare(w: Workload) -> dict:
    import forebay

    out_dir = os.path.join(RESULTS, f"prepare-{w.name}")
    t = time.perf_counter()
    if w.name == "image":
        if os.path.exists(os.path.join(out_dir, "_forebay")):
            import shutil

            shutil.rmtree(os.path.join(out_dir, "_forebay"))
        ix = forebay.index.files(out_dir, os.path.join(w.folder, "*/*.jpg"), fields_from_path=forebay.index.PARENT)
    else:
        sys.path.insert(0, os.path.join(ZOO, "mnist_from_loader"))
        import forebay_loader
        import reference

        ix = forebay_loader.convert(reference.dataset(w.root, transform=None), out_dir)
    dt = time.perf_counter() - t
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out_dir) for f in fs)
    return dict(seconds=dt, rows=ix.rows, bytes_written=size)


def run_one(args) -> dict:
    w = Workload(args.workload)
    cfg = dict(workload=w.name, mode=args.mode, loader=args.loader, n=args.n, keyed=args.keyed, method=args.method)
    if args.mode in ("data", "train"):
        res = run_timed(w, args.loader, args.n, args.mode == "train")
    elif args.mode == "model":
        res = run_model(w)
    elif args.mode == "order":
        res = run_order(w, args.loader, args.n, args.keyed)
    elif args.mode == "resume":
        res = run_resume(w, args.loader, args.n, args.method)
    else:
        res = run_prepare(w)
    return dict(cfg, **res, env=environment())


# ---------------------------------------------------------------------------------------------- sweep and report

WORKERS = (0, 1, 2, 4, 6, 8)
THREADS = (1, 2, 4, 6, 8, 0)  # 0: forebay's default tuning


def configs(workload: str) -> list[list[str]]:
    c = [["model"], ["prepare"]]
    c += [["data", "torch", str(n)] for n in WORKERS] + [["data", "forebay", str(n)] for n in THREADS]
    c += [["train", "torch", str(n)] for n in WORKERS] + [["train", "forebay", "0"]]
    c += [
        ["resume", "torch", "6", "--method", "replay"],
        ["resume", "torch", "0", "--method", "stateful"],
        ["resume", "torch", "6", "--method", "stateful"],
        ["resume", "forebay", "0"],
    ]
    return c


def checks(workload: str) -> list[list[str]]:
    c = [["order", "torch", str(n)] for n in (0, 1, 2, 4, 8)] + [["order", "torch", "4"]]
    c += [["order", "torch", str(n), "--keyed"] for n in (0, 2, 8)]
    c += [["order", "forebay", str(n)] for n in (1, 2, 8, 0)]
    return c


def sweep(args):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{args.workload}.jsonl")
    w = Workload(args.workload)

    def one(cfg):
        mode, rest = cfg[0], cfg[1:]
        cmd = [sys.executable, __file__, "run", args.workload, mode]
        if rest:
            cmd += ["--loader", rest[0], "--n", rest[1]] + rest[2:]
        print(" ".join(cmd[2:]), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("MIGBENCH ")), None)
        if r.returncode or line is None:
            print(f"  failed ({r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}", flush=True)
            return
        with open(path, "a") as f:
            f.write(line[len("MIGBENCH ") :] + "\n")
        res = json.loads(line[len("MIGBENCH ") :])
        print("  " + ", ".join(f"{k}={v:.4g}" for k, v in res.items() if isinstance(v, float)), flush=True)

    for _ in range(args.repeats):
        _bench.warm(*w.data_dirs)
        for cfg in configs(args.workload):
            one(cfg)
    _bench.warm(*w.data_dirs)
    for cfg in checks(args.workload):
        one(cfg)


def _load(workload: str) -> list[dict]:
    with open(os.path.join(RESULTS, f"{workload}.jsonl")) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _spread(v: list[float], fmt: str = "{:,.0f}") -> str:
    v = [x for x in v if x is not None]
    if not v:
        return ""
    s = fmt.format(statistics.median(v))
    return s if len(v) == 1 else f"{s} ({fmt.format(min(v))} to {fmt.format(max(v))})"


def report(args):
    rows = _load(args.workload)
    gb, mb = 2**30, 2**20
    env = rows[-1]["env"]
    print(
        f"machine: {env['cpus']} CPUs (affinity {env['affinity']}), {env['gpu']}; start method {env['start_method']};"
        f" RLIMIT_NOFILE {env['nofile']}, RLIMIT_MEMLOCK {env['memlock']}, cgroup memory.max {env['cgroup_memory_max']};"
        f" torch {env['torch']}, Python {env['python']}"
    )
    for r in rows:
        if r["mode"] == "model":
            print(f"model alone: {r['samples_per_s']:,.0f} samples/s, {r['step_ms']:.2f} ms per step")
    prep = [r for r in rows if r["mode"] == "prepare"]
    if prep:
        print(
            f"prepare: {_spread([r['seconds'] for r in prep], '{:.1f}')} s, {prep[0]['rows']} rows, "
            f"{prep[0]['bytes_written'] / mb:.1f} MB written"
        )

    def name(r):
        return f"torch, {r['n']} workers" if r["loader"] == "torch" else f"forebay, {r['n'] or 'default'} threads"

    for mode in ("data", "train"):
        groups: dict[str, list[dict]] = {}
        for r in rows:
            if r["mode"] == mode:
                groups.setdefault(name(r), []).append(r)
        if not groups:
            continue
        print(
            f"\n{mode}:\n| loader | samples/s | first batch, s | wait p95, ms | wait p99, ms | wait share |"
            " peak PSS, GB | shm, GB | pinned, MB | VRAM, GB | worker private at first batch, MB |"
            " worker private growth over an epoch, MB | main private growth, MB |"
        )
        print("|---" * 13 + "|")
        for k, rs in groups.items():
            wp0 = [sum(r["first_private"]["workers"]) / mb for r in rs]
            grow = [
                (sum(r["epoch_private"]["workers"]) - sum(r["first_private"]["workers"])) / mb
                for r in rs
                if r["epoch_private"]
            ]
            mgrow = [(r["epoch_private"]["main"] - r["first_private"]["main"]) / mb for r in rs if r["epoch_private"]]
            print(
                f"| {k} | {_spread([r['samples_per_s'] for r in rs])} | {_spread([r['ttfb_s'] for r in rs], '{:.2f}')}"
                f" | {_spread([r['wait_p95_ms'] for r in rs], '{:.1f}')} | {_spread([r['wait_p99_ms'] for r in rs], '{:.1f}')}"
                f" | {_spread([100 * r['wait_share'] for r in rs], '{:.0f}%')}"
                f" | {_spread([r['pss_peak'] / gb for r in rs], '{:.2f}')} | {_spread([r['shm_added_peak'] / gb for r in rs], '{:.2f}')}"
                f" | {_spread([r['pinned_bytes'] / mb for r in rs])} | {_spread([r['vram_peak'] / gb for r in rs], '{:.2f}')}"
                f" | {_spread(wp0)} | {_spread(grow)} | {_spread(mgrow)} |"
            )
    train = {}
    for r in rows:
        if r["mode"] == "train":
            train.setdefault(name(r), []).append(r["samples_per_s"])
    fb = [k for k in train if k.startswith("forebay")]
    if prep and fb:
        n = Workload(args.workload).n
        prep_s = statistics.median(r["seconds"] for r in prep)
        fb_pass = n / statistics.median(train[fb[0]])
        print(
            f"\npayback: forebay's preparation {prep_s:.1f} s; a pass through the model with {fb[0]}: {fb_pass:.1f} s"
        )
        print(
            "| torch loader | a pass, s | saved per pass, s | passes to pay back the preparation |\n|---|---|---|---|"
        )
        for k, v in train.items():
            if k.startswith("torch"):
                ref_pass = n / statistics.median(v)
                saved = ref_pass - fb_pass
                pays = f"{prep_s / saved:.2f}" if saved > 0 else "no payback"
                print(f"| {k} | {ref_pass:.1f} | {saved:.1f} | {pays} |")
    orders = [r for r in rows if r["mode"] == "order"]
    if orders:
        print("\norder and draws, first 3 batches, against the first configuration of the same loader:")
        for loader, keyed in (("torch", False), ("torch", True), ("forebay", False)):
            rs = [r for r in orders if r["loader"] == loader and r["keyed"] == keyed]
            if not rs:
                continue
            base = rs[0]
            for k, r in enumerate(rs[1:], 1):
                if any(q["n"] == r["n"] for q in rs[:k]):  # a repeat: compare with that configuration's first run
                    base = next(q for q in rs[:k] if q["n"] == r["n"])
                else:
                    base = rs[0]
                same_order = r["indices"] == base["indices"]
                pairs = [
                    (a, b)
                    for ia, da, ib, db in zip(base["indices"], base["digests"], r["indices"], r["digests"])
                    for a, b in zip(sorted(zip(ia, da)), sorted(zip(ib, db)))
                ]
                same_px = sum(a == b for a, b in pairs)
                print(
                    f"  {loader}{' keyed' if keyed else ''} n={base['n']} vs n={r['n']}: order equal {same_order}, "
                    f"samples equal {same_px} of {len(pairs)}"
                )
    res = [r for r in rows if r["mode"] == "resume"]
    if res:
        print(
            "\n| resume | checkpoint, bytes | save, ms | to the first resumed batch, s | next 4 batches: order, pixels |"
        )
        print("|---|---|---|---|---|")
        groups = {}
        for r in res:
            groups.setdefault((r["loader"], r["method"], r["n"]), []).append(r)
        for (loader, method, n), rs in groups.items():
            print(
                f"| {loader} {method if loader == 'torch' else 'state_dict'}, n={n} | {_spread([r['ckpt_bytes'] for r in rs])}"
                f" | {_spread([1e3 * r['save_s'] for r in rs], '{:.1f}')} | {_spread([r['resume_first_batch_s'] for r in rs], '{:.2f}')}"
                f" | {sum(all(r['order_equal']) for r in rs)}/{len(rs)} runs equal, "
                f"{sum(all(r['pixels_equal']) for r in rs)}/{len(rs)} runs equal |"
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("workload", choices=("image", "mnist"))
    r.add_argument("mode", choices=("data", "train", "model", "order", "resume", "prepare"))
    r.add_argument("--loader", choices=("torch", "forebay"), default="torch")
    r.add_argument("--n", type=int, default=0, help="torch: num_workers; forebay: loader threads (0: default)")
    r.add_argument("--keyed", action="store_true")
    r.add_argument("--method", choices=("replay", "stateful"), default=None)
    s = sub.add_parser("sweep")
    s.add_argument("workload", choices=("image", "mnist"))
    s.add_argument("--repeats", type=int, default=3)
    p = sub.add_parser("report")
    p.add_argument("workload", choices=("image", "mnist"))
    a = ap.parse_args()
    if a.cmd == "run":
        print("MIGBENCH " + json.dumps(run_one(a)), flush=True)
    elif a.cmd == "sweep":
        sweep(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
