"""Throughput, timm ImageNet recipe (ImageNet-500 train JPEG folder, B 256): timm
create_transform + ImageFolder in a torch DataLoader (best num_workers) + timm Mixup on the GPU, vs
forebay on the folder as-is vs primed + tuned. All deliver normalised float32 [256, 3, 224, 224] and
soft targets [256, C] on the GPU.
python zoo/image_cls_timm/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402

folder, index_dir, bake_dir = sys.argv[1:4]
B = 256
C = len([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])


def canonical(workers):
    from timm.data import Mixup
    from torchvision.datasets import ImageFolder

    ds = ImageFolder(folder, reference.transform())
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, prefetch_factor=4)
    mix = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=C)

    def gen():
        while True:
            for x, y in dl:
                x, y = mix(x.cuda(non_blocking=True), y.cuda(non_blocking=True))
                yield x, y
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["target"]
        finally:
            it.close()
    return gen


if not os.path.exists(os.path.join(index_dir, "_forebay")):
    import forebay

    forebay.index.files(index_dir, os.path.join(folder, "*/*.jpg"), fields_from_path=forebay.index.PARENT)
asis = L.pipeline(index_dir, batch=B, num_classes=C)
w, _ = _bench.best_workers(canonical)
primed_only = _bench.primed(asis, bake_dir, tune=False)  # (what priming alone buys)
primed = _bench.primed(asis, bake_dir)
_bench.compare("image_cls_timm", {f"timm DataLoader (workers {w})": lambda: canonical(w),
                                  "forebay as-is (JPEG folder)": forebay_run(asis),
                                  "forebay primed": forebay_run(primed_only),
                                  "forebay primed + tuned": forebay_run(primed)})
_bench.profile("image_cls_timm", "forebay as-is", asis)
_bench.profile("image_cls_timm", "forebay primed", primed)
