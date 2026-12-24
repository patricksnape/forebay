"""Multi-GPU and multi-node data loading: how forebay feeds N GPUs on one machine, and K machines simulated on one.

  # 4 ranks as 2 "nodes" of 2 GPUs, one process per GPU, ResNet-18 steps, ranks coupled by a per-step barrier
  python bench/train/multigpu.py run --index IN500_INDEX --nodes 2 --gpus-per-node 2 --arch resnet18 --sync barrier
  # the same 4 ranks from 2 processes, each driving its node's GPUs (to_torch(device=[...]))
  python bench/train/multigpu.py run --index IN500_INDEX --nodes 2 --gpus-per-node 2 --mode devices
  python bench/train/multigpu.py report RUN_DIR [RUN_DIR ...]
  python bench/train/multigpu.py check --index IN500_INDEX          # rank correctness, no GPU needed

Ranks: `--nodes K --gpus-per-node G` makes N = K x G data-parallel ranks over one global batch (`--batch`, split
N ways). Node k's ranks get the machine's cores / K between them (`forebay.host.limits` for forebay, worker counts
for the torch DataLoader and FFCV), so each simulated node has its own CPU budget; GPU g of node k is
`--gpu-ids[(k * G + g) % len(gpu-ids)]`, so ranks can share a GPU for a dry run on one card.

Modes:
- `procs`: one process per rank (torchrun's layout, and FFCV's), each with `Plan(world_size=N, rank=r)`.
- `devices`: one process per node, `Plan(world_size=K, rank=k)` with `to_torch(device=[...its G GPUs])`.

Per step each rank does: wait for its batch (host time blocked: `wait_ms`), the training step (`--arch`, or
`--compute-ms` of GPU busy work as a stand-in, or nothing), then `--sync`:
- `none`: ranks run free. `report` also gives the coupled estimate: step s takes the slowest rank's wait + step,
  as under DDP (every rank's step s is the same planned step, so the logs align without a cluster). Use this for
  ranks in separate containers (different machines), which cannot reach each other.
- `barrier`: a gloo all-reduce of one number per step after a CUDA sync (DDP's coupling, without the gradient
  traffic), between processes on one machine.
- `ddp`: torch DDP with NCCL (needs one distinct GPU per rank).

Each process writes OUT/rank-NN.jsonl: one line per step (rank, node, step, wait_ms, step_ms, t) and a summary.
`report` prints aggregate images/s (the global batch over the slowest rank's time), per-rank rates, wait p50/p99,
scaling against the same run's 1-rank row if given, and for `--sync none` the coupled estimate.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# --- one process: build the loader, run the steps, log them

def _rank_main(a: argparse.Namespace) -> None:
    import torch

    import contention as C   # (the ffcv-imagenet trainer, the loaders' input conversion)

    K, G, N = a.nodes, a.gpus_per_node, a.nodes * a.gpus_per_node
    ids = [int(x) for x in a.gpu_ids.split(",")]
    node = a.node
    ranks = list(range(node * G, (node + 1) * G)) if a.mode == "devices" else [a.rank]
    devs = [ids[r % len(ids)] for r in ranks]
    procs_per_node = 1 if a.mode == "devices" else G
    cores = max(1, (a.cores or os.cpu_count() or 1) // K // procs_per_node)
    local_batch = a.batch // N
    if a.pin:   # this process's own slice of the CPUs (the process index: the rank, or the node in devices mode)
        cpus = sorted(os.sched_getaffinity(0))
        p_i = node if a.mode == "devices" else a.rank
        os.sched_setaffinity(0, cpus[p_i * cores:(p_i + 1) * cores] or cpus)
    torch.cuda.set_device(devs[0])

    if a.sync in ("barrier", "ddp"):
        import torch.distributed as dist

        dist.init_process_group("nccl" if a.sync == "ddp" else "gloo", rank=a.rank, world_size=a.world,
                                init_method=f"tcp://127.0.0.1:{a.port}")

    mean = torch.tensor(C.MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(C.STD, device="cuda").view(1, 3, 1, 1).half() * 255

    per_dev = {}

    def norm(d):
        """mean, std on device `d` (devices mode delivers each GPU's batch on its own device)."""
        if d not in per_dev:
            per_dev[d] = (mean.to(d), std.to(d))
        return per_dev[d]

    def batches():
        """Yields, per step, a list of (images, labels) per device of this process."""
        if a.loader in ("forebay", "forebay_primed"):
            import forebay

            if not a.auto_cores:   # (else forebay divides the cores it detects among the GPUs it sees itself)
                forebay.host.limits(cores=cores)
            world_size, rank = (K, node) if a.mode == "devices" else (N, a.rank)
            p = _forebay_pipeline(a, world_size, rank)
            if a.loader == "forebay_primed":
                from forebay.priming import primed_pipeline

                p = primed_pipeline(p, a.primed)
            dev = [f"cuda:{d}" for d in devs] if a.mode == "devices" else f"cuda:{devs[0]}"
            it = p.to_torch(dev).steps()
            try:
                for _, b in it:
                    bs = b if isinstance(b, list) else [b]
                    yield [(C.to_model_input(x["image"], *norm(x["image"].device)), x["label"].long() % a.classes)
                           for x in bs]
            finally:
                it.close()
        elif a.loader == "torch":
            assert a.mode == "procs", "the torch DataLoader is one process per rank"
            yield from ([x] for x in _torch_loader(a, local_batch, cores, N, mean, std))
        elif a.loader == "ffcv":
            assert a.mode == "procs", "FFCV is one process per rank"
            yield from ([x] for x in _ffcv_loader(a, local_batch, cores, devs[0], mean, std))
        else:
            raise SystemExit(f"--loader {a.loader}: forebay, forebay_primed, torch or ffcv")

    trainers = []
    if a.arch != "none":
        for d in devs:
            with torch.cuda.device(d):
                trainers.append(C.Trainer(a.arch, a.classes, local_batch, a.lr))
        if a.sync == "ddp":
            trainers[0].model = torch.nn.parallel.DistributedDataParallel(trainers[0].model, device_ids=[devs[0]])
    busy = None
    if a.compute_ms and not trainers:
        busy = [torch.randn(2048, 2048, device=f"cuda:{d}", dtype=torch.float16) for d in devs]
        busy_iters = _calibrate(busy[0], a.compute_ms)

    log = open(os.path.join(a.out, f"rank-{a.rank:02d}.jsonl"), "w")
    it = batches()
    t_first = None
    waits, steps = [], []
    for s in range(a.warmup + a.steps):
        t0 = time.perf_counter()
        got = next(it)
        t1 = time.perf_counter()
        for j, (x, y) in enumerate(got):
            if trainers:
                with torch.cuda.device(devs[j]):
                    trainers[j].step(x, y)
            elif busy is not None:
                with torch.cuda.device(devs[j]):
                    for _ in range(busy_iters):
                        busy[j] @ busy[j]
        if a.sync == "barrier":
            for d in devs:
                torch.cuda.synchronize(d)
            import torch.distributed as dist

            dist.all_reduce(torch.zeros(1))
        elif trainers or busy is not None:
            for d in devs:
                torch.cuda.synchronize(d)
        t2 = time.perf_counter()
        if s == a.warmup:
            t_first = t0
        if s >= a.warmup:
            waits.append((t1 - t0) * 1e3)
            steps.append((t2 - t1) * 1e3)
            log.write(json.dumps(dict(rank=a.rank, ranks=ranks, node=node, step=s, wait_ms=round(waits[-1], 3),
                                      step_ms=round(steps[-1], 3), t=time.time())) + "\n")
    wall = time.perf_counter() - t_first
    log.write(json.dumps(dict(summary=True, rank=a.rank, ranks=ranks, node=node, devices=devs, mode=a.mode,
                              loader=a.loader, arch=a.arch, compute_ms=a.compute_ms, sync=a.sync, nodes=K, gpus=G,
                              batch=a.batch, local_batch=local_batch, cores=cores, steps=a.steps, wall_s=wall,
                              img_s=local_batch * len(ranks) * a.steps / wall)) + "\n")
    log.close()
    if a.sync in ("barrier", "ddp"):
        import torch.distributed as dist

        dist.destroy_process_group()


def _forebay_pipeline(a: argparse.Namespace, world_size: int, rank: int):
    """The forebay loader's pipeline (RandomResizedCrop + flip on decode), one rank's share."""
    import forebay

    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(a.index), global_batch_size=a.batch, seed=0,
                                          world_size=world_size, rank=rank), forebay.Image(jpeg=forebay.Jpeg(a.jpeg)), forebay.Fields("label")).transform(forebay.RandomResizedCrop(a.res, scale=(0.08, 1.0)),
                                                       forebay.HFlip()))


def _torch_loader(a, local_batch, workers, n, mean, std):
    """ImageFolder + RandomResizedCrop + flip, this rank's shard (DistributedSampler), pinned, to the GPU."""
    import torch
    from torchvision import datasets, transforms

    import contention as C

    tf = transforms.Compose([transforms.RandomResizedCrop(a.res, antialias=True), transforms.RandomHorizontalFlip(),
                             transforms.PILToTensor()])
    ds = datasets.ImageFolder(a.folder, transform=tf)
    sampler = torch.utils.data.distributed.DistributedSampler(ds, num_replicas=n, rank=a.rank, shuffle=True, seed=0)
    dl = torch.utils.data.DataLoader(ds, batch_size=local_batch, sampler=sampler, num_workers=workers,
                                     pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        for x, y in dl:
            yield C.to_model_input(x.cuda(non_blocking=True), mean, std), y.cuda(non_blocking=True) % a.classes
        epoch += 1


def _ffcv_loader(a, local_batch, workers, dev, mean, std):
    """ffcv-imagenet's train loader on this rank's GPU; with --sync barrier / ddp, FFCV's own rank split
    (distributed=True, which reads torch.distributed's rank and world size)."""
    import itertools

    import torch
    from ffcv.fields.basics import IntDecoder
    from ffcv.fields.rgb_image import RandomResizedCropRGBImageDecoder
    from ffcv.loader import Loader, OrderOption
    from ffcv.transforms import RandomHorizontalFlip, Squeeze, ToDevice, ToTensor, ToTorchImage

    import contention as C

    d = torch.device(f"cuda:{dev}")
    loader = Loader(a.beton, batch_size=local_batch, num_workers=workers, order=OrderOption.RANDOM, os_cache=True,
                    drop_last=True, distributed=a.sync != "none",
                    pipelines={"image": [RandomResizedCropRGBImageDecoder((a.res, a.res)), RandomHorizontalFlip(),
                                         ToTensor(), ToDevice(d, non_blocking=True), ToTorchImage()],
                               "label": [IntDecoder(), ToTensor(), Squeeze(), ToDevice(d, non_blocking=True)]})
    for _ in itertools.count():
        for x, y in loader:
            yield C.to_model_input(x, mean, std), y.long() % a.classes


def _calibrate(m, ms: float) -> int:
    """Matmuls of `m` per `ms` of GPU time on this card."""
    import torch

    for _ in range(3):
        m @ m
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        m @ m
    torch.cuda.synchronize()
    per = (time.perf_counter() - t) / 20 * 1e3
    return max(1, round(ms / per))


# --- the launcher

def _ram_used() -> int:
    """Machine-wide anonymous + shared memory in bytes (/proc/meminfo AnonPages + Shmem): every process's heap,
    pinned buffers and shared memory (DataLoader workers' tensors), not the page cache. It reads the same inside
    sandboxes (gVisor) whose per-process RSS is wrong."""
    kv = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            kv[k] = int(v.split()[0]) * 1024
    return kv["AnonPages"] + kv["Shmem"]


class _RamPeak:
    """The peak of `_ram_used()` over a run, sampled every 0.2 s from the launcher, against the value at start."""

    def __init__(self) -> None:
        import threading

        self.base = self.peak = _ram_used()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while not self._stop.wait(0.2):
            self.peak = max(self.peak, _ram_used())

    def stop(self) -> float:
        """GB added at the peak."""
        self._stop.set()
        self._t.join()
        return (self.peak - self.base) / 1e9


def run(a: argparse.Namespace) -> int:
    if a.loader == "forebay_primed" and not os.path.exists(a.primed):   # (primed once, before the ranks start)
        from forebay.priming import prime_for

        prime_for(_forebay_pipeline(a, 1, 0), a.primed)
    K, G = a.nodes, a.gpus_per_node
    if a.batch % (K * G):
        raise SystemExit(f"--batch {a.batch} does not split over {K * G} ranks")
    out = a.out or os.path.join("multigpu-runs", time.strftime("%Y%m%d-%H%M%S")
                                + f"-{a.loader}-{a.mode}-k{K}g{G}-{a.arch}-{a.sync}")
    os.makedirs(out, exist_ok=True)
    procs = []
    ram = _RamPeak()
    world = K if a.mode == "devices" else K * G
    for p in range(1 if a.solo else world):   # (--solo: the layout's first process alone, at its share of cores)
        node = p if a.mode == "devices" else p // G
        rank = p
        argv = [sys.executable, "-u", os.path.abspath(__file__), "_rank", "--rank", str(rank), "--node", str(node),
                "--world", str(world), "--out", out, *_passthrough(a)]
        procs.append(subprocess.Popen(argv, stdout=open(os.path.join(out, f"proc-{p:02d}.log"), "w"),
                                      stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump({"ram_added_gb": ram.stop()}, f)
    print(f"{out}: process exit codes {rcs}")
    report_dirs([out])
    return 0 if all(rc == 0 for rc in rcs) else 1


def _passthrough(a: argparse.Namespace) -> list[str]:
    keys = ("index", "primed", "folder", "beton", "loader", "mode", "nodes", "gpus_per_node", "gpu_ids", "cores",
            "batch", "res", "jpeg", "arch", "lr", "classes", "compute_ms", "sync", "steps", "warmup", "port")
    out = (["--pin"] if a.pin else []) + (["--auto-cores"] if a.auto_cores else [])
    for k in keys:
        v = getattr(a, k)
        if v is not None:
            out += [f"--{k.replace('_', '-')}", str(v)]
    return out


# --- the report

def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def report_dirs(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        per_rank, summ = {}, []
        for f in sorted(os.listdir(d)):
            if not (f.startswith("rank-") and f.endswith(".jsonl")):
                continue
            for line in open(os.path.join(d, f)):
                r = json.loads(line)
                if r.get("summary"):
                    summ.append(r)
                else:
                    per_rank.setdefault(r["rank"], []).append(r)
        if not summ:
            print(f"{d}: no summaries (a process failed: see proc-*.log)")
            continue
        s0 = summ[0]
        ranks = sum(len(s["ranks"]) for s in summ)
        wall = max(s["wall_s"] for s in summ)
        agg = sum(s["local_batch"] * len(s["ranks"]) for s in summ) * s0["steps"] / wall   # (the ranks that ran)
        waits = [x["wait_ms"] for rs in per_rank.values() for x in rs]
        steps_by = {}
        for rs in per_rank.values():
            for x in rs:
                steps_by.setdefault(x["step"], []).append(x["wait_ms"] + x["step_ms"])
        coupled = statistics.mean(max(v) for v in steps_by.values()) if steps_by else float("nan")
        row = dict(dir=d, loader=s0["loader"], mode=s0["mode"], nodes=s0["nodes"], gpus=s0["gpus"], ranks=ranks,
                   arch=s0["arch"], sync=s0["sync"], cores_per_proc=s0["cores"], img_s=agg,
                   img_s_per_rank=agg / ranks, wait_p50=_pct(waits, 0.5), wait_p99=_pct(waits, 0.99),
                   coupled_img_s=agg * wall / s0["steps"] / coupled * 1e3 if coupled == coupled else None)
        rj = os.path.join(d, "run.json")
        row["ram_added_gb"] = json.load(open(rj))["ram_added_gb"] if os.path.exists(rj) else None
        rows.append(row)
        print(f"{d}\n  {row['loader']} {row['mode']} {row['nodes']} node(s) x {row['gpus']} GPU(s) = {ranks} ranks, "
              f"{row['arch']}, sync {row['sync']}, {row['cores_per_proc']} cores per process")
        print(f"  {agg:,.0f} img/s ({agg / ranks:,.0f} per rank); wait p50 {row['wait_p50']:.1f} ms, p99 "
              f"{row['wait_p99']:.1f} ms" + (f"; coupled (DDP) estimate {row['coupled_img_s']:,.0f} img/s"
                                              if s0["sync"] == "none" and row["coupled_img_s"] else "")
              + (f"; RAM +{row['ram_added_gb']:.1f} GB (machine, all processes)" if row["ram_added_gb"] is not None
                 else ""))
    return rows


# --- rank correctness (no GPU)

def check(a: argparse.Namespace) -> int:
    """The ranks' slices concatenate to the 1-rank global batch for N = 1, 2, 4, 8 (Plan.view, no IO), and a run
    checkpointed on 4 ranks resumes on 2 with the uninterrupted global batches (iteration on the CPU)."""
    import dataclasses

    import numpy as np

    import forebay

    plan = forebay.Plan(forebay.Dataset(a.index), global_batch_size=a.batch, seed=0)

    def view(n, r, steps):
        p = forebay.Pipeline(dataclasses.replace(plan, world_size=n, rank=r), forebay.Image(), forebay.Fields("label")).transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        sm = p.plan.view(steps=steps).samples
        return [sm["row"][sm["step"] == s].tolist() for s in range(steps)]

    ok = True
    ref = view(1, 0, a.steps)
    for n in (2, 4, 8):
        parts = [view(n, r, a.steps) for r in range(n)]
        same = all(sum((parts[r][s] for r in range(n)), []) == ref[s] for s in range(a.steps))
        print(f"{n} ranks concatenate to the 1-rank batches over {a.steps} steps: {same}")
        ok &= same

    def rows(n, r, k, state=None):
        p = forebay.Pipeline(dataclasses.replace(plan, world_size=n, rank=r), forebay.Image(), forebay.Fields("label")).transform(forebay.RandomResizedCrop(32), forebay.HFlip()).to_numpy()
        if state is not None:
            p.load_state_dict(state)
        it = p.steps()
        got = [np.asarray(next(it)[1]["row"]).tolist() for _ in range(k)]
        it.close()
        return got, p

    _, p4 = rows(4, 0, 3)
    state = p4.state_dict()
    resumed = [sum((rows(2, r, 2, state)[0][s] for r in range(2)), []) for s in range(2)]
    same = resumed == ref[3:5]
    print(f"checkpoint on 4 ranks after 3 steps, resume on 2: the uninterrupted steps 3-4: {same}")
    ok &= same
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "_rank"):
        p = sub.add_parser(name)
        p.add_argument("--index", help="forebay dataset (the ImageFolder's index)")
        p.add_argument("--primed", help="forebay prime of --index (--loader forebay_primed)")
        p.add_argument("--folder", help="ImageFolder root (--loader torch)")
        p.add_argument("--beton", help="FFCV .beton (--loader ffcv)")
        p.add_argument("--loader", default="forebay", help="forebay, forebay_primed, torch or ffcv")
        p.add_argument("--mode", default="procs", choices=("procs", "devices"))
        p.add_argument("--nodes", type=int, default=1, help="simulated machines")
        p.add_argument("--gpus-per-node", type=int, default=1)
        p.add_argument("--gpu-ids", default=None, help="GPUs to place ranks on, round robin (default: all visible)")
        p.add_argument("--cores", type=int, default=None, help="cores of the whole machine (default: all)")
        p.add_argument("--batch", type=int, default=1024, help="the global batch")
        p.add_argument("--res", type=int, default=160)
        p.add_argument("--jpeg", default="cpu", help="forebay JPEG decode: cpu, gpu or hardware")
        p.add_argument("--arch", default="none", help="none, resnet18 or resnet50 (ffcv-imagenet's step)")
        p.add_argument("--lr", type=float, default=0.5)
        p.add_argument("--classes", type=int, default=1000)
        p.add_argument("--compute-ms", type=float, default=0.0, help="GPU busy work per step instead of a model")
        p.add_argument("--sync", default="none", choices=("none", "barrier", "ddp"))
        p.add_argument("--pin", action="store_true", help="pin each process to its own slice of the CPUs")
        p.add_argument("--solo", action="store_true", help="run only the layout's first process")
        p.add_argument("--auto-cores", action="store_true",
                       help="forebay: state no cores (its default split among the GPUs a process sees, as under torchrun)")
        p.add_argument("--steps", type=int, default=60)
        p.add_argument("--warmup", type=int, default=10)
        p.add_argument("--port", type=int, default=29533)
        p.add_argument("--out", default=None)
        if name == "_rank":
            p.add_argument("--rank", type=int, required=True)
            p.add_argument("--node", type=int, required=True)
            p.add_argument("--world", type=int, required=True)
    p = sub.add_parser("report")
    p.add_argument("dirs", nargs="+")
    p = sub.add_parser("check")
    p.add_argument("--index", required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=8)
    a = ap.parse_args(argv)
    if getattr(a, "gpu_ids", "x") is None:
        import torch

        a.gpu_ids = ",".join(str(i) for i in range(max(1, torch.cuda.device_count())))
    if a.cmd == "run":
        return run(a)
    if a.cmd == "_rank":
        _rank_main(a)
        return 0
    if a.cmd == "report":
        report_dirs(a.dirs)
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
