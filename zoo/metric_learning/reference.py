"""pytorch-metric-learning's MPerClassSampler (v3), used as is: each batch is `batch / m` classes
taken in a rotating random order (every class equally often) with `m` members each, members also
taken in rotation (each sample used about equally); an epoch covers the largest class.
Source: https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py

Upstream (README.md links each line, and says where this differs):
https://github.com/KevinMusgrave/pytorch-metric-learning/tree/0e0a963a047c4c3e92c262d49f6ae41553338f8b
"""
import torch
from pytorch_metric_learning.samplers import MPerClassSampler


def batches(labels, m: int, batch: int, seed: int = 0):
    """The sampler's batches (lists of row indices) for one epoch."""
    g = torch.Generator().manual_seed(seed)
    s = MPerClassSampler(list(labels), m=m, batch_size=batch, generator=g)
    return [list(b) for b in s]
