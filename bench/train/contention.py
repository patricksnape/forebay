"""Loader vs trainer contention: ffcv-imagenet's ResNet training step (github.com/libffcv/ffcv-imagenet,
Apache-2.0: BlurPool on strided convs, channels_last, fp16 autocast + GradScaler, SGD momentum 0.9 with no weight
decay on BN, label smoothing 0.1, per-iteration LR from the cyclic schedule; reimplemented here, see
bench/train/README.md) fed by forebay or by a torch DataLoader, against the same step on GPU-resident batches.

  python bench/train/contention.py --index IN500_INDEX --folder IN500_FOLDER --arch resnet18 --res 160 --batch 1024

For each loader it measures, in one process, one GPU:
  trainer   the step alone on a fixed batch already on the GPU (no loader running) -> img/s, GPU ms per step
  loader    the loader alone (batches materialised on the GPU, no training) -> img/s
  joint     training fed by the loader -> img/s, GPU ms per step (CUDA events around the step), host ms waiting for
            the next batch, and the machine's resources (CPU cores, SM %, PCIe) while it runs
contention = 1 - joint / min(trainer, loader): the part of the slower side lost to running both; the step slowdown
(joint GPU ms / alone GPU ms - 1) is the trainer's share (loader kernels, memory bandwidth, launch gaps).
One JSON line per loader: TRAINBENCH {...}."""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "zoo"))
import _bench  # noqa: E402 (Usage: CPU cores, SM %, PCIe while a block runs)

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class BlurPoolConv2d(torch.nn.Module):
    """ffcv-imagenet's BlurPool: a fixed 3x3 binomial blur before every strided conv (in_channels >= 16)."""

    def __init__(self, conv):
        super().__init__()
        f = torch.tensor([[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]]) / 16.0
        self.conv = conv
        self.register_buffer("blur_filter", f.repeat(conv.in_channels, 1, 1, 1))

    def forward(self, x):
        x = F.conv2d(x, self.blur_filter, stride=1, padding=(1, 1), groups=self.conv.in_channels)
        return self.conv(x)


def blurpool(mod):
    for name, child in mod.named_children():
        if isinstance(child, torch.nn.Conv2d) and max(child.stride) > 1 and child.in_channels >= 16:
            setattr(mod, name, BlurPoolConv2d(child))
        else:
            blurpool(child)


class Trainer:
    """ffcv-imagenet's train_loop body (rn18/rn50 configs) for a fixed step count."""

    def __init__(self, arch, num_classes, batch, lr_per_1024, epochs=16, peak_epoch=2, steps_per_epoch=1000):
        torch.backends.cudnn.benchmark = True
        m = getattr(torchvision.models, arch)(num_classes=num_classes)
        blurpool(m)
        self.model = m.to(memory_format=torch.channels_last).cuda()
        bn = [v for k, v in self.model.named_parameters() if "bn" in k]
        other = [v for k, v in self.model.named_parameters() if "bn" not in k]
        lr = lr_per_1024 * batch / 1024                       # (the configs' lr is for batch 1024)
        self.opt = torch.optim.SGD([{"params": bn, "weight_decay": 0.0}, {"params": other, "weight_decay": 5e-5}],
                                   lr=lr, momentum=0.9)
        self.scaler = torch.amp.GradScaler()
        self.loss = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
        self.lr, self.epochs, self.peak, self.spe, self.it = lr, epochs, peak_epoch, steps_per_epoch, 0

    def step(self, images, target):
        ep = self.it / self.spe                                # cyclic: 1e-4 lr -> lr at peak -> 0 at the end
        lr = float(np.interp([ep], [0, self.peak, self.epochs], [1e-4 * self.lr, self.lr, 0])[0])
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = self.loss(self.model(images), target)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.it += 1
        return loss


def to_model_input(img_u8_nhwc_or_nchw, mean, std):
    """uint8 images (NHWC or NCHW) -> fp16 normalised NCHW channels_last, on the GPU (FFCV's ToTorchImage +
    NormalizeImage(float16))."""
    x = img_u8_nhwc_or_nchw
    if x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2)
    x = x.contiguous(memory_format=torch.channels_last).half()
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


# --- loaders: each yields (images fp16 NCHW channels_last on the GPU, labels int64 on the GPU)

def forebay_loader(index, batch, res, threads, num_classes, primed=None, jpeg="cpu", jpeg_share=0.25, resize="gpu",
                   prefetch=None, reads=None):
    import forebay as fb

    p = (fb.Pipeline(fb.Plan(fb.Dataset(index), global_batch_size=batch, seed=0))
         .image(jpeg=fb.Jpeg(jpeg), jpeg_share=jpeg_share, resize_on=fb.ResizeOn(resize)).transform(fb.RandomResizedCrop(res, scale=(0.08, 1.0)), fb.HFlip()))  # RRC + flip on decode
    if primed:                                                 # the same pipeline reading a primed dataset (forebay.prime)
        from forebay.priming import prime_for, primed_pipeline

        if not os.path.exists(primed):                         # (primed here when absent, as the zoo does)
            prime_for(p, primed)
        p = primed_pipeline(p, primed, **({"reads": fb.Reads(reads)} if reads else {}))
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1).half() * 255
    tp = p.to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=threads or None, prefetch=prefetch)))

    def gen():
        it = iter(tp)
        try:
            for _, b in it:
                yield to_model_input(b["image"], mean, std), b["label"].long() % num_classes
        finally:
            it.close()
    return gen()


def torch_loader(folder, batch, res, workers, num_classes):
    from torchvision import datasets, transforms

    tf = transforms.Compose([transforms.RandomResizedCrop(res, antialias=True), transforms.RandomHorizontalFlip(),
                             transforms.PILToTensor()])
    ds = datasets.ImageFolder(folder, transform=tf)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, persistent_workers=True, prefetch_factor=4)
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1).half() * 255

    def gen():
        while True:
            for x, y in dl:
                yield (to_model_input(x.cuda(non_blocking=True), mean, std),
                       y.cuda(non_blocking=True) % num_classes)
    return gen()


def ffcv_loader(beton, batch, res, workers, num_classes):
    """ffcv-imagenet's train loader (RandomResizedCropRGBImageDecoder + flip, os_cache, RANDOM order on one GPU as
    its in_memory=1 configs), then the same fp16 normalise as the other loaders (FFCV's NormalizeImage step)."""
    import itertools

    from ffcv.fields.basics import IntDecoder
    from ffcv.fields.rgb_image import RandomResizedCropRGBImageDecoder
    from ffcv.loader import Loader, OrderOption
    from ffcv.transforms import RandomHorizontalFlip, Squeeze, ToDevice, ToTensor, ToTorchImage

    dev = torch.device("cuda:0")
    loader = Loader(beton, batch_size=batch, num_workers=workers, order=OrderOption.RANDOM, os_cache=True,
                    drop_last=True,
                    pipelines={"image": [RandomResizedCropRGBImageDecoder((res, res)), RandomHorizontalFlip(),
                                         ToTensor(), ToDevice(dev, non_blocking=True), ToTorchImage()],
                               "label": [IntDecoder(), ToTensor(), Squeeze(), ToDevice(dev, non_blocking=True)]})
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1).half() * 255

    def gen():
        for _ in itertools.count():
            for x, y in loader:
                yield to_model_input(x, mean, std), y.long() % num_classes
    return gen()


def synthetic(batch, res, num_classes):
    """A fixed uint8 batch on the GPU, normalised every step like the loaders' batches (so the baseline pays the same
    per-batch conversion and contention counts only the loader)."""
    x = torch.randint(0, 256, (batch, res, res, 3), dtype=torch.uint8, device="cuda")
    y = torch.randint(0, num_classes, (batch,), device="cuda")
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1).half() * 255
    while True:
        yield to_model_input(x, mean, std), y


# --- measurements

def time_train(trainer, batches, steps, warmup, stream=None, profile=0):
    """Run warmup + steps training steps (on `stream`, e.g. a high-priority one); returns img/s, GPU ms per step (CUDA
    events), host ms waiting for data; profile > 0: the last `profile` steps under torch.profiler (CUPTI: every kernel
    and copy in the process, forebay's included) -> a per-kernel GPU-time table."""
    import contextlib

    ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
    with ctx:
        return _time_train(trainer, batches, steps, warmup, profile)


def _time_train(trainer, batches, steps, warmup, profile):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
    wait = []
    for _ in range(warmup):
        x, y = next(batches)
        trainer.step(x, y)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    for i in range(steps):
        tw = time.perf_counter()
        x, y = next(batches)
        wait.append(time.perf_counter() - tw)
        ev[i][0].record()
        trainer.step(x, y)
        ev[i][1].record()
        n += x.shape[0]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gpu = [a.elapsed_time(b) for a, b in ev]
    kernels = None
    if profile:
        kernels = _profile(trainer, batches, profile)
    return dict(kernels=kernels, img_s=n / dt, gpu_ms_p50=statistics.median(gpu), gpu_ms_mean=statistics.fmean(gpu),
                wait_ms_p50=1e3 * statistics.median(wait), wait_ms_mean=1e3 * statistics.fmean(wait), wall_s=dt)


def _profile(trainer, batches, steps):
    """GPU time per kernel / copy over `steps` joint steps (torch.profiler, CUDA activity: every kernel and copy in
    the process, forebay's Rust-launched ones included), ms per step, plus subtotals: forebay's kernels (by the names
    in forebay.kernels.signatures), host -> device copies, everything."""
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile

        try:
            from forebay.kernels.signatures import KERNEL_NAMES as fb_names
        except ImportError:
            fb_names = ("image_crop_resize", "jpeg_ycc_to_rgb", "blob_", "patch_gather", "color_convert", "augment",
                        "randaugment", "mixup", "geometric", "heatmap", "mosaic")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                x, y = next(batches)
                trainer.step(x, y)
            torch.cuda.synchronize()
        rows, tot, fbt, h2d = [], 0.0, 0.0, 0.0
        for e in prof.key_averages():
            if getattr(e, "device_type", None) != DeviceType.CUDA:
                continue
            t = (getattr(e, "device_time_total", None) or getattr(e, "self_device_time_total", 0) or 0) / 1e3 / steps
            if not t:
                continue
            rows.append((e.key[:90], round(t, 3), e.count // max(steps, 1)))
            tot += t
            if any(n in e.key for n in fb_names):
                fbt += t
            if "HtoD" in e.key or "Memcpy H" in e.key:
                h2d += t
        rows.sort(key=lambda r: -r[1])
        return dict(gpu_ms_per_step=round(tot, 2), forebay_kernels_ms=round(fbt, 2), h2d_ms=round(h2d, 2),
                    top=rows[:30], timeline=_timeline(prof, steps))
    except Exception as e:  # noqa: BLE001 (CUPTI may be unavailable in a sandbox)
        return dict(error=repr(e)[:300])


def _timeline(prof, steps):
    """From the profile's GPU events: the trainer streams' idle time per step (gaps > 0.2 ms between their merged
    kernels), how much of it falls inside a large host -> device copy (the lanes' batch uploads), and the uploads'
    overlap with trainer kernels. Separates 'the step waits for an upload' from host-side launch delays."""
    import json
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        prof.export_chrome_trace(f.name)
        ev = json.load(open(f.name))["traceEvents"]
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy")]
    up = [e for e in gpu if e["cat"] == "gpu_memcpy" and e["dur"] > 300 and "HtoD" in e["name"]]
    lane = {e["args"].get("stream") for e in up}
    tk = sorted((e for e in gpu if e["cat"] == "kernel" and e["args"].get("stream") not in lane and e["dur"] > 5),
                key=lambda e: e["ts"])
    busy = []
    for e in tk:
        a, b = e["ts"], e["ts"] + e["dur"]
        if busy and a <= busy[-1][1] + 20:
            busy[-1][1] = max(busy[-1][1], b)
        else:
            busy.append([a, b])
    gaps = [(x[1], y[0]) for x, y in zip(busy, busy[1:]) if y[0] - x[1] > 200]

    def inter(a, b, evs):
        t = 0.0
        for e in evs:
            lo, hi = max(a, e["ts"]), min(b, e["ts"] + e["dur"])
            t += max(hi - lo, 0)
        return t
    idle = sum(b - a for a, b in gaps)
    idle_up = sum(inter(a, b, up) for a, b in gaps)
    up_tot = sum(e["dur"] for e in up)
    up_over = sum(min(inter(e["ts"], e["ts"] + e["dur"], tk), e["dur"]) for e in up)
    return dict(trainer_idle_ms_per_step=round(idle / 1e3 / steps, 2), idle_during_upload_ms_per_step=round(
        idle_up / 1e3 / steps, 2), uploads_ms_per_step=round(up_tot / 1e3 / steps, 2),
        upload_overlapped=round(up_over / max(up_tot, 1), 2), gaps=len(gaps))


def time_loader(batches, steps, warmup):
    for _ in range(warmup):
        next(batches)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    for _ in range(steps):
        x, _ = next(batches)
        n += x.shape[0]
    torch.cuda.synchronize()
    return dict(img_s=n / (time.perf_counter() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", help="forebay dataset (index of the ImageFolder, or a primed set)")
    ap.add_argument("--folder", help="ImageFolder root (torch DataLoader)")
    ap.add_argument("--primed", help="forebay prime of --index (loader forebay_baked)")
    ap.add_argument("--reads", default=None, choices=["items", "blocks"],
                    help="how loader forebay_baked reads the primed copy (default: what prime_for chose)")
    ap.add_argument("--beton", help="FFCV .beton (loader ffcv)")
    ap.add_argument("--prefetch", type=int, default=None, help="forebay to_torch(prefetch=): batches produced ahead "
                    "on helper threads (None: the pipeline's default)")
    ap.add_argument("--resize", default="gpu", help="forebay crop / resize: gpu or cpu (finished pixels uploaded once)")
    ap.add_argument("--trainer-priority", type=int, default=None,
                    help="run the training step on a CUDA stream of this priority (e.g. -3: highest)")
    ap.add_argument("--profile", type=int, default=0, help="profile this many joint steps (per-kernel GPU time)")
    ap.add_argument("--jpeg", default="cpu", help="forebay JPEG decode: cpu / gpu / hardware")
    ap.add_argument("--jpeg-share", type=float, default=0.25, help="jpeg=hardware: share of images to the engine")
    ap.add_argument("--loaders", default="forebay,torch", help="forebay, forebay_baked, torch, ffcv (comma list)")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--res", type=int, default=160)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.5, help="lr for batch 1024 (rn18 configs 0.5, rn50 1.7)")
    ap.add_argument("--classes", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--workers", type=int, default=0, help="torch DataLoader workers (0: cores)")
    ap.add_argument("--threads", type=int, default=0, help="forebay threads (0: default)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    try:
        from forebay.host import cores
    except ImportError:                                       # (FFCV's environment has no forebay)
        def cores():
            return len(os.sched_getaffinity(0))

    workers = a.workers or cores()
    base = dict(arch=a.arch, res=a.res, batch=a.batch, steps=a.steps, gpu=torch.cuda.get_device_name(0),
                cores=cores(), tag=a.tag)

    trainer = Trainer(a.arch, a.classes, a.batch, a.lr)
    tstream = torch.cuda.Stream(priority=a.trainer_priority) if a.trainer_priority is not None else None
    base["trainer_priority"] = a.trainer_priority
    alone = time_train(trainer, synthetic(a.batch, a.res, a.classes), a.steps, a.warmup, stream=tstream,
                       profile=a.profile)
    base["trainer_profile"] = (alone.get("kernels") or {}).get("timeline")
    print(f"trainer alone ({a.arch} @ {a.res}, batch {a.batch}): {alone['img_s']:.0f} img/s, "
          f"GPU {alone['gpu_ms_p50']:.1f} ms/step", flush=True)
    for name in a.loaders.split(","):
        if name == "forebay":
            make = lambda: forebay_loader(a.index, a.batch, a.res, a.threads, a.classes,  # noqa: E731
                                          jpeg=a.jpeg, jpeg_share=a.jpeg_share, resize=a.resize, prefetch=a.prefetch)
            knob = dict(threads=a.threads or None, jpeg=a.jpeg, jpeg_share=a.jpeg_share, resize=a.resize,
                        prefetch=a.prefetch)
        elif name == "forebay_baked":
            make = lambda: forebay_loader(a.index, a.batch, a.res, a.threads, a.classes, a.primed,  # noqa: E731
                                          jpeg=a.jpeg, jpeg_share=a.jpeg_share, resize=a.resize, prefetch=a.prefetch,
                                          reads=a.reads)
            knob = dict(threads=a.threads or None, primed=a.primed, jpeg=a.jpeg, jpeg_share=a.jpeg_share, resize=a.resize,
                        prefetch=a.prefetch, reads=a.reads)
        elif name == "ffcv":
            make = lambda: ffcv_loader(a.beton, a.batch, a.res, workers, a.classes)  # noqa: E731
            knob = dict(workers=workers, beton=os.path.basename(a.beton))
        elif name == "torch":
            make = lambda: torch_loader(a.folder, a.batch, a.res, workers, a.classes)  # noqa: E731
            knob = dict(workers=workers)
        else:
            raise SystemExit(f"unknown loader {name}")
        u = _bench.Usage()
        with u:                                       # (the generator lives through the block: workers counted alive)
            g = make()
            ld = time_loader(g, a.steps, a.warmup)
        load_res = u.line()
        g.close()
        u = _bench.Usage()
        with u:
            g = make()
            joint = time_train(trainer, g, a.steps, a.warmup, stream=tstream, profile=a.profile)
        joint_res = u.line()
        g.close()
        bound = min(alone["img_s"], ld["img_s"])
        rec = dict(base, loader=name, **knob, trainer_img_s=alone["img_s"], trainer_gpu_ms=alone["gpu_ms_p50"],
                   loader_img_s=ld["img_s"], loader_resources=load_res, joint_img_s=joint["img_s"],
                   joint_gpu_ms=joint["gpu_ms_p50"], joint_wait_ms=joint["wait_ms_p50"],
                   joint_wait_ms_mean=joint["wait_ms_mean"], joint_resources=joint_res,
                   contention=1 - joint["img_s"] / bound,
                   step_slowdown=joint["gpu_ms_p50"] / alone["gpu_ms_p50"] - 1,
                   bound_by="loader" if ld["img_s"] < alone["img_s"] else "trainer", kernels=joint["kernels"])
        print(f"  {name:8s} loader alone {ld['img_s']:7.0f} img/s | joint {joint['img_s']:7.0f} img/s "
              f"(contention {rec['contention']:+.1%}, step GPU {joint['gpu_ms_p50']:.1f} ms = "
              f"{rec['step_slowdown']:+.1%}, wait {joint['wait_ms_p50']:.1f} ms) | {joint_res}", flush=True)
        print("TRAINBENCH " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
