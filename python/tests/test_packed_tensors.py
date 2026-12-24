"""Small tensor items on a GPU: a step's items uploaded together, and every row kept in GPU memory
(`forebay.tuning.Pools(gpu_pool_mb=)`). Both give the host pipeline's batches: every dtype and item
size, short ragged items, failed items, partial and weighted epochs, and a resumed stream."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
    ),
    pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning"),
]

ROWS = 50
#: Items of the wrong size: they fail.
BAD = (4, 31)
POOL = forebay.Tuning(pools=forebay.tuning.Pools(gpu_pool_mb=16))


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = str(tmp_path_factory.mktemp("packed") / "ds")
    rng = np.random.default_rng(0)
    writer.write(
        d,
        {
            "image": writer.Tensor(forebay.DType.UINT8, (1, 28, 28)),
            "odd": writer.Tensor(forebay.DType.UINT8, (3, 7)),
            "latent": writer.Tensor(forebay.DType.FLOAT32, (4, 5)),
            "words": writer.Blob(),
            "damaged": writer.Blob(),
            "label": "int64",
        },
        [
            {
                "image": list(rng.integers(0, 256, (ROWS, 1, 28, 28), np.uint8)),
                "odd": list(rng.integers(0, 256, (ROWS, 3, 7), np.uint8)),
                "latent": list(rng.normal(size=(ROWS, 4, 5)).astype(np.float32)),
                "words": [np.arange(r % 6, dtype=np.int32).tobytes() for r in range(ROWS)],
                "damaged": [
                    np.full(3 if r in BAD else 4, r, np.int16).tobytes() for r in range(ROWS)
                ],
                "label": np.arange(ROWS),
            }
        ],
        group_rows=16,
    )
    return d


def _plain() -> tuple[Any, ...]:
    return (
        forebay.Tensor("image"),
        forebay.Tensor("odd"),
        forebay.Tensor("latent"),
        forebay.Tensor("words", dtype=forebay.DType.INT32, shape=(None,), pad=6),
        forebay.Fields("label"),
    )


def _damaged() -> tuple[Any, ...]:
    return (
        forebay.Tensor("odd"),
        forebay.Tensor("damaged", dtype=forebay.DType.INT16, shape=(4,)),
    )


def _pipe(dataset_dir: str, sources: tuple[Any, ...], **plan: Any) -> forebay.Pipeline:
    p = forebay.Plan(forebay.Dataset(dataset_dir), global_batch_size=8, seed=1, **plan)
    return forebay.Pipeline(p, *sources)


def _host(v: Any) -> Any:
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v)


def _batches(p: forebay.Pipeline, n: int) -> list[tuple[int, dict[str, Any]]]:
    it = p.steps()
    out = [(s, {k: _host(v) for k, v in b.items()}) for s, b in (next(it) for _ in range(n))]
    it.close()
    return out


def _same(a: list[tuple[int, dict[str, Any]]], b: list[tuple[int, dict[str, Any]]]) -> None:
    assert len(a) == len(b) > 0
    for (s, x), (t, y) in zip(a, b, strict=True):
        assert s == t and x.keys() == y.keys()
        for k in x:
            np.testing.assert_array_equal(x[k], y[k], err_msg=f"{k} of step {s}")


@pytest.mark.parametrize("tuning", [None, POOL], ids=["uploaded", "pool"])
@pytest.mark.parametrize(
    "plan",
    [
        {},
        {"last": forebay.Last.PARTIAL},
        {"weights": [0.0, 3.0] * (ROWS // 2)},
        {"rank": 1, "world_size": 2},
    ],
    ids=["wrap", "partial", "weights", "rank"],
)
def test_batches_are_the_hosts(
    dataset_dir: str, plan: dict[str, Any], tuning: forebay.Tuning | None
) -> None:
    p = _pipe(dataset_dir, _plain(), **plan)
    _same(_batches(p.to_numpy(), 16), _batches(p.to_torch("cuda:0", tuning=tuning), 16))


@pytest.mark.parametrize("tuning", [None, POOL], ids=["uploaded", "pool"])
@pytest.mark.parametrize("on_failure", [forebay.OnFailure.REPLACE, forebay.OnFailure.ZERO])
def test_failed_items_are_the_hosts(
    dataset_dir: str, tuning: forebay.Tuning | None, on_failure: forebay.OnFailure
) -> None:
    p = _pipe(dataset_dir, _damaged())
    host = _batches(p.to_numpy(on_failure=on_failure), 14)
    assert sum(int(b["failures"]) for _, b in host) >= 2 * len(BAD)
    gpu = p.to_torch("cuda:0", tuning=tuning, on_failure=on_failure)
    _same(host, _batches(gpu, 14))


@pytest.mark.parametrize("tuning", [None, POOL], ids=["uploaded", "pool"])
def test_a_resumed_stream_continues(dataset_dir: str, tuning: forebay.Tuning | None) -> None:
    p = _pipe(dataset_dir, _plain()).to_torch("cuda:0", tuning=tuning)
    whole = _batches(p, 12)
    it = p.steps()
    for _ in range(5):
        next(it)
    state = p.state_dict()
    it.close()
    q = _pipe(dataset_dir, _plain()).to_torch("cuda:0", tuning=tuning)
    q.load_state_dict(state)
    _same(whole[5:], _batches(q, 7))


@pytest.mark.parametrize("tuning", [None, POOL], ids=["uploaded", "pool"])
def test_arrays_of_any_channels_are_normalised(
    dataset_dir: str, tuning: forebay.Tuning | None
) -> None:
    p = _pipe(dataset_dir, (forebay.Tensor("image", role=forebay.Role.IMAGE),))
    p = p.transform(forebay.Normalize((0.13,), (0.31,)))
    gpu = p.to_torch("cuda:0", tuning=tuning)
    assert gpu._native_prefix() == 1
    for (_, a), (_, b) in zip(_batches(p.to_numpy(), 5), _batches(gpu, 5), strict=True):
        assert b["image"].dtype == np.float32 and b["image"].shape == (8, 1, 28, 28)
        np.testing.assert_allclose(a["image"], b["image"], rtol=1e-6, atol=1e-6)


def test_a_pool_too_small_for_the_rows_is_left_off(dataset_dir: str, tmp_path: Path) -> None:
    big = str(tmp_path / "big")
    x = np.arange(80 * 32 * 1024, dtype=np.uint8).reshape(80, -1)
    writer.write(big, {"x": writer.Tensor(forebay.DType.UINT8, (32 * 1024,))}, [{"x": list(x)}])
    tuning = forebay.Tuning(pools=forebay.tuning.Pools(gpu_pool_mb=1))
    p = _pipe(big, (forebay.Tensor("x"),))
    _same(_batches(p.to_numpy(), 11), _batches(p.to_torch("cuda:0", tuning=tuning), 11))


@pytest.mark.parametrize("tuning", [None, POOL], ids=["uploaded", "pool"])
def test_closing_early_ends_the_lane(dataset_dir: str, tuning: forebay.Tuning | None) -> None:
    for n in (0, 1, 3):
        it = _pipe(dataset_dir, _plain()).to_torch("cuda:0", tuning=tuning).steps()
        for _ in range(n):
            next(it)
        it.close()
