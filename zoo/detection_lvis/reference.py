"""detectron2's LVIS training sampling, ported line for line (detectron2 needs a compiled install):
- RepeatFactorTrainingSampler.repeat_factors_from_category_frequency: f(c) = images containing c
  / images; r(c) = max(1, sqrt(t / f(c))); an image's repeat factor = max over its categories.
  https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/samplers/distributed_sampler.py
- RepeatFactorTrainingSampler._get_epoch_indices: stochastic rounding per epoch,
  rep = floor(r) + (U < frac(r)), each index repeated rep times, then shuffled.
- AspectRatioGroupedDataset: two buckets (w > h, else); a batch is yielded when a bucket fills.
  https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/common.py

Upstream (README.md links each line, and says where this differs):
https://github.com/facebookresearch/detectron2/tree/8b61e102e7708427e039ecd9691bf159f4d34e5d
"""
import math

import numpy as np


def repeat_factors(cats, thresh: float = 0.001) -> np.ndarray:
    counts: dict = {}
    for cs in cats:
        for c in set(cs):
            counts[c] = counts.get(c, 0) + 1
    n = len(cats)
    rep_c = {c: max(1.0, math.sqrt(thresh / (k / n))) for c, k in counts.items()}
    return np.array([max(rep_c[c] for c in set(cs)) for cs in cats])


def epoch_indices(rf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    frac = rf - np.floor(rf)
    rep = np.floor(rf) + (rng.random(len(rf)) < frac)
    idx = np.repeat(np.arange(len(rf)), rep.astype(np.int64))
    return idx[rng.permutation(len(idx))]


def grouped_batches(indices, landscape: np.ndarray, batch: int):
    buckets = {True: [], False: []}
    for i in indices:
        b = buckets[bool(landscape[i])]
        b.append(int(i))
        if len(b) == batch:
            yield list(b)
            b.clear()


def batches(cats, landscape, batch: int, epochs: int, thresh: float = 0.001, seed: int = 0):
    rf = repeat_factors(cats, thresh)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(epochs):
        out.extend(grouped_batches(epoch_indices(rf, rng), landscape, batch))
    return out, rf
