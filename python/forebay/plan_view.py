"""What a pipeline will read, as columns: for plots, comparisons and throughput estimates.

    view = pipe.plan_view(steps=500)              # no IO, no GPU
    view.samples["label"], view.steps["gets"]     # numpy columns (pandas: view.to_pandas())
    view.summary()                                # distribution + request numbers
    view.estimate(latency_ms=25, bandwidth_gbps=1, concurrency=64, decode_ms_per_sample=0.5)
    pipe.plan_view(shuffle="runs:64").summary()   # compare another plan

samples (one row per planned image / clip): step, slot, position, epoch, unit (planned unit), row
(first dataset row read), rows (rows read: clip frames), label, bytes.
steps (one row per step): step, group (first step of the merge group its reads go out with),
samples, reads, bytes, gets and fetched (merged GETs split between the steps they serve, by bytes).
"""
from __future__ import annotations

import math

import numpy as np


class PlanView:
    def __init__(self, samples: dict, steps: dict, *, source: str, batch: int, shuffle: str, epoch_samples: int,
                 ceiling: dict | None = None):
        self.samples = {k: np.asarray(v) for k, v in samples.items()}
        self.steps = {k: np.asarray(v) for k, v in steps.items()}
        self.source, self.batch, self.shuffle = source, batch, shuffle
        self.epoch_samples = epoch_samples
        #: The IO-free limit measured by Pipeline.ceiling(), if it ran.
        self.ceiling = ceiling

    def __repr__(self):
        s = self.summary()
        return (f"PlanView({self.source}, shuffle={self.shuffle!r}, {s['steps']} steps x {self.batch}: "
                f"{s['gets_per_sample']:.2f} GETs / sample, {s['mb_per_get']:.2f} MB / GET)")

    def to_pandas(self):
        """(samples, steps) as pandas DataFrames."""
        import pandas as pd

        return pd.DataFrame(self.samples), pd.DataFrame(self.steps)

    def summary(self) -> dict:
        """The sample distribution and the request numbers of the viewed steps."""
        sm, st = self.samples, self.steps
        n, steps = len(sm["step"]), len(st["step"])
        labels = sm["label"]
        per_batch = [len(np.unique(labels[sm["step"] == s])) for s in st["step"][: min(steps, 200)]]
        counts = np.bincount(labels - labels.min()) if n else np.zeros(1)
        counts = counts[counts > 0]
        p = counts / max(counts.sum(), 1)
        gets, fetched = float(st["gets"].sum()), float(st["fetched"].sum())
        return {
            "steps": steps,
            "samples": n,
            "epochs": sorted(set(int(e) for e in np.unique(sm["epoch"]))) if n else [],
            "epoch_fraction": n / max(self.epoch_samples, 1),
            "distinct_units": int(len(np.unique(sm["unit"]))) if n else 0,
            "labels": int(len(counts)),
            "label_entropy_bits": float(-(p * np.log2(p)).sum()) if len(p) else 0.0,
            "labels_per_batch_mean": float(np.mean(per_batch)) if per_batch else 0.0,
            "bytes_per_sample": {q: float(np.percentile(sm["bytes"], q)) for q in (5, 50, 95)} if n else {},
            "gets_per_step": gets / max(steps, 1),
            "gets_per_sample": gets / max(n, 1),
            "mb_per_get": fetched / max(gets, 1) / 1e6,
            "over_read": fetched / max(float(st["bytes"].sum()), 1) - 1,
        }

    def estimate(self, latency_ms: float | None = None, bandwidth_gbps: float | None = None,
                 concurrency: int | None = None, decode_ms_per_sample: float | None = None,
                 decode_threads: int = 1, step_ms: float | None = None) -> dict:
        """A throughput model of the viewed steps (a pipelined loader runs at its slowest stage):
        - IO per step: its GETs over `concurrency` streams, each paying `latency_ms`, plus its fetched
          bytes at `bandwidth_gbps`. Defaults by source: object storage 25 ms, 1 GB/s, 64 streams;
          local files 0.1 ms, 3 GB/s, 16.
        - decode per step: samples x `decode_ms_per_sample` / `decode_threads` (None: not modelled;
          explain() reports the measured cost as decode_ms_per_sample).
        - training per step: `step_ms`, default the measured Pipeline.ceiling().
        Returns per-step io_ms / decode_ms / bound_ms arrays, samples_per_s, the binding stage, and
        each stage's own samples/s (so an agent can plot where speedups stop paying)."""
        remote = "://" in self.source
        lat = latency_ms if latency_ms is not None else (25.0 if remote else 0.1)
        bw = (bandwidth_gbps if bandwidth_gbps is not None else (1.0 if remote else 3.0)) * 1e9
        conc = concurrency or (64 if remote else 16)
        st = self.steps
        io = st["gets"] / conc * lat + st["fetched"] / bw * 1e3
        dec = (st["samples"] * decode_ms_per_sample / decode_threads if decode_ms_per_sample is not None
               else np.zeros_like(io))
        train = step_ms if step_ms is not None else (self.ceiling or {}).get("step_ms")
        tr = np.full_like(io, train if train is not None else 0.0)
        bound = np.maximum(np.maximum(io, dec), tr)
        samples = float(st["samples"].sum())

        def rate(ms):
            t = float(np.sum(ms))
            return samples / (t / 1e3) if t > 0 else math.inf

        stages = {"io": rate(io), "decode": rate(dec), "train": rate(tr)}
        binding = min(stages, key=stages.get)
        return {
            "io_ms": io, "decode_ms": dec, "bound_ms": bound,
            "samples_per_s": rate(bound),
            "stage_samples_per_s": stages,
            "binding": binding,
            "model": {"latency_ms": lat, "bandwidth_gbps": bw / 1e9, "concurrency": conc,
                      "decode_ms_per_sample": decode_ms_per_sample, "decode_threads": decode_threads,
                      "step_ms": train},
        }
