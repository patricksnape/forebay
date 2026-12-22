"""Runs a pipeline's stages on the engine's delivery thread or from Python, and compares the two.

The path is switched on the class: `Pipeline.epoch` iterates a copy, which has none of the
attributes set on the pipeline itself. Each run checks which path it took."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

import numpy as np

import forebay


@contextmanager
def path(native: bool) -> Iterator[None]:
    """Run the loops inside on the delivery thread, or with every stage from Python."""
    started: list[Any] = []
    deliver = forebay.Pipeline._deliver

    def counted(self: Any, engine: Any, todo: Any) -> None:
        started.append(engine)
        deliver(self, engine, todo)

    with mock.patch.object(forebay.Pipeline, "_deliver", counted):
        if native:
            yield
        else:
            with mock.patch.object(forebay.Pipeline, "_native_prefix", lambda self: 0):
                yield
    assert bool(started) == native, "the loop took the other path"


def batches(p: Any, epochs: Iterable[int] = (0, 1), native: bool = True) -> list[Any]:
    with path(native):
        return [b for e in epochs for _, b in p.epoch(e)]


def assert_same(got: list[Any], want: list[Any]) -> None:
    """The same keys, dtypes and values, bit for bit (NaN equals NaN)."""
    import torch

    assert len(got) == len(want) > 0
    for g, w in zip(got, want):
        assert g.keys() == w.keys()
        for k in g:
            assert type(g[k]) is type(w[k]), k
            if isinstance(g[k], torch.Tensor):
                assert g[k].dtype == w[k].dtype and g[k].device == w[k].device, k
                np.testing.assert_array_equal(_host(g[k]), _host(w[k]), err_msg=k)
            elif isinstance(g[k], list):
                assert len(g[k]) == len(w[k]), k
                for a, b in zip(g[k], w[k]):
                    assert a.dtype == b.dtype, k
                    np.testing.assert_array_equal(a, b, err_msg=k)
            else:
                np.testing.assert_array_equal(g[k], w[k], err_msg=k)


def _host(t: Any) -> np.ndarray:
    return t.cpu().float().numpy() if t.dtype.is_floating_point else t.cpu().numpy()


def both(p: Any, stages: int) -> list[Any]:
    """Two epochs from the delivery thread, which runs all `stages`, checked against Python's."""
    assert p._native_prefix() == stages == len(p._maps)
    got = batches(p)
    assert_same(got, batches(p, native=False))
    return got
