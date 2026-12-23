"""mmdet3d CBGSDataset._get_sample_indices (open-mmlab/mmdetection3d mmdet3d/datasets/
dataset_wrappers.py, dev-1.x; Apache-2.0), ported: per class the samples containing it; D = their
total; each class draws int(n_c x (1/C) / (n_c / D)) = int(D / C) samples with replacement from its
own (np.random.choice); the list is drawn once and reused every epoch (shuffled by the sampler).

Upstream (README.md links each line, and says where this differs):
https://github.com/open-mmlab/mmdetection3d/tree/fe25f7a51d36e3702f961e198894580d83c4387b
"""
import numpy as np


def sample_indices(cats, num_classes, rng):
    cls = {c: [] for c in range(num_classes)}
    for i, cs in enumerate(cats):
        for c in set(cs):
            cls[c].append(i)
    dup = sum(len(v) for v in cls.values())
    dist = {k: len(v) / dup for k, v in cls.items()}
    frac = 1.0 / num_classes
    out = []
    for k, inds in cls.items():
        ratio = frac / dist[k]
        out += rng.choice(inds, int(len(inds) * ratio)).tolist()
    return out


def expected_uses(cats, num_classes):
    n = np.zeros(num_classes)
    for cs in cats:
        for c in set(cs):
            n[c] += 1
    per = int(n.sum() / num_classes)
    return np.array([sum(per / n[c] for c in set(cs)) for cs in cats]), per * num_classes
