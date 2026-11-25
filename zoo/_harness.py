"""Shared helpers for zoo checks: distribution distances and a small results report."""
from __future__ import annotations

import json
import sys

import numpy as np


def frequencies(values, n: int | None = None) -> np.ndarray:
    """Normalised counts of integer values (0..n-1)."""
    v = np.asarray(values, np.int64)
    c = np.bincount(v, minlength=n or (int(v.max()) + 1 if len(v) else 0)).astype(float)
    return c / max(c.sum(), 1.0)


def tv(p, q) -> float:
    """Total variation distance between two distributions over the same support."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(len(p), len(q))
    p, q = np.pad(p, (0, n - len(p))), np.pad(q, (0, n - len(q)))
    return 0.5 * float(np.abs(p / max(p.sum(), 1e-12) - q / max(q.sum(), 1e-12)).sum())


def expected_tv(n_draws: int, support: int) -> float:
    """Typical TV distance between an empirical distribution of n draws and its source, for a
    roughly uniform source over `support` values (sampling noise: ~ sqrt(support / (2 pi n)))."""
    return float(np.sqrt(support / (2 * np.pi * max(n_draws, 1))))


class Report:
    """Collects named results; `check(name, ok, **values)` records and prints; `done()` exits
    non-zero if any check failed and prints a JSON summary line (for the zoo index)."""

    def __init__(self, entry: str):
        self.entry, self.rows, self.failed = entry, [], 0

    def check(self, name: str, ok: bool, **values):
        self.rows.append({"check": name, "ok": bool(ok), **values})
        self.failed += not ok
        vals = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items())
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {vals}")

    def gap(self, text: str):
        self.rows.append({"gap": text})
        print(f"[gap] {text}")

    def done(self):
        print("ZOO " + json.dumps({"entry": self.entry, "failed": self.failed, "rows": self.rows}))
        sys.exit(1 if self.failed else 0)
