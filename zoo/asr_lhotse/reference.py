"""Lhotse DynamicBucketingSampler (lhotse.dataset.sampling.dynamic_bucketing; Apache-2.0), run on
cuts with the dataset's durations (the sampler only needs durations): duration bins by
estimate_duration_buckets (equal total duration per bucket), TimeConstraint(max_duration,
quadratic_duration): a batch's padded size num_cuts x longest_seen <= max_duration, random ready
bucket from a buffer, drop_last False. One epoch of batches as lists of row indices.

Upstream (README.md links each line, and says where this differs):
https://github.com/lhotse-speech/lhotse/tree/d72ceb0ed13ef61e9bccef8daba6992688387e4c
"""
import numpy as np
from lhotse import CutSet
from lhotse.dataset.sampling.dynamic_bucketing import DynamicBucketingSampler, estimate_duration_buckets
from lhotse.testing.dummies import dummy_cut


def cuts(durations):
    return CutSet.from_cuts(dummy_cut(i, duration=float(d)) for i, d in enumerate(durations))


def edges(durations, num_buckets=10):
    return [float(x) for x in estimate_duration_buckets(cuts(durations), num_buckets=num_buckets)]


def epoch(durations, max_duration, num_buckets=10, quadratic=None, seed=0, max_cuts=None):
    cs = cuts(durations)
    s = DynamicBucketingSampler(cs, max_duration=max_duration, num_buckets=num_buckets, shuffle=True, seed=seed,
                                quadratic_duration=quadratic, max_cuts=max_cuts, buffer_size=20000,
                                duration_bins=estimate_duration_buckets(cs, num_buckets=num_buckets))
    return [[int(c.id.split("-")[-1]) if not str(c.id).isdigit() else int(c.id) for c in b] for b in s]
