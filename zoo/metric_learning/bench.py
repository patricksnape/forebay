"""Throughput, metric learning P x K batches (ImageNet-500 train JPEG folder, B 256 = 64 classes x
4): torchvision ImageFolder + pytorch-metric-learning MPerClassSampler + RandomResizedCrop / flip /
Normalize in a torch DataLoader (best num_workers) vs forebay on the folder as-is (index_files,
nothing copied) vs forebay primed for the pipeline + tuned. All deliver normalised float32
[256, 3, 224, 224] + labels on the GPU.
python zoo/metric_learning/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import _bench  # noqa: E402

import forebay  # noqa: E402

folder, index_dir, bake_dir = sys.argv[1:4]
B, M = 256, 4
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def canonical(workers):
    import torchvision.transforms as T
    from pytorch_metric_learning.samplers import MPerClassSampler
    from torchvision.datasets import ImageFolder

    ds = ImageFolder(folder, T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(),
                                        T.Normalize(MEAN, STD)]))
    sampler = MPerClassSampler(ds.targets, m=M, batch_size=B, num_batches=10**5)
    # (pytorch-metric-learning >= 3: MPerClassSampler yields whole batches of indices)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=workers, pin_memory=True,
                                     prefetch_factor=4)

    def gen():
        for x, y in dl:
            yield x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    return gen()


def pipeline(uri):
    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=B, seed=0, weights=forebay.Balance("label"), rule=forebay.PerBatch("label", k=M),
                   epoch_size=10**7, window=forebay.StorageWindow(reuse=8, pool_mb=256, block_mb=16))
    return forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(MEAN, STD))


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["label"]
        finally:
            it.close()
    return gen


if not os.path.exists(os.path.join(index_dir, "_forebay")):

    forebay.index.files(index_dir, os.path.join(folder, "*/*.jpg"), fields_from_path=forebay.index.PARENT)
asis = pipeline(index_dir)
w, _ = _bench.best_workers(canonical)
primed = _bench.primed(asis, bake_dir)
_bench.compare("metric_learning", {f"PML + ImageFolder (workers {w})": lambda: canonical(w),
                                   "forebay as-is (JPEG folder)": forebay_run(asis),
                                   "forebay primed + tuned": forebay_run(primed)})
_bench.profile("metric_learning", "forebay as-is", asis)
_bench.profile("metric_learning", "forebay primed", primed)
