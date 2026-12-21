"""Keys forebay writes (forebay.keys): user names that collide are refused, and maps may not touch
them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import Meta


def _vectors(tmp_path: Path, columns: tuple[str, ...]) -> forebay.Plan:
    vecs = np.arange(48, dtype=np.float32).reshape(16, 3)
    with writer.Writer(str(tmp_path / "ds"), {c: writer.Blob() for c in columns}) as w:
        w.write({c: [row.tobytes() for row in vecs] for c in columns})
    return forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")),
        global_batch_size=4,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
    )


def test_a_column_named_like_a_key_forebay_writes_is_refused(tmp_path: Path) -> None:
    plan = _vectors(tmp_path, ("position", "x"))
    with pytest.raises(
        ValueError, match=r"'position' is a key forebay writes.*forebay\.keys\.Meta\.POSITION"
    ):
        forebay.Pipeline(
            plan, forebay.Tensor("position", dtype=forebay.DType.FLOAT32, shape=(3,))
        ).to_numpy()
    # A ragged column reserves its lengths' key.
    with pytest.raises(ValueError, match=r"'x_len'.*length_of"):
        forebay.Pipeline(
            plan,
            forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(None,), pad=3),
            forebay.Tensor("x_len", dtype=forebay.DType.FLOAT32, shape=(3,)),
        ).to_numpy()


def test_keys_are_plain_strings(tmp_path: Path) -> None:
    plan = _vectors(tmp_path, ("x",))
    _, b = next(
        iter(
            forebay.Pipeline(
                plan, forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(3,))
            ).to_numpy()
        )
    )
    assert b[Meta.ROW] is b["row"] and Meta.POSITION in b


def test_a_map_may_change_data_but_not_forebays_keys(tmp_path: Path) -> None:
    plan = _vectors(tmp_path, ("x",))
    pipe = forebay.Pipeline(plan, forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(3,)))

    def scale(b: dict) -> dict:
        b["x"] = b["x"] * 2
        return b

    _, b = next(iter(pipe.map(scale).to_numpy()))
    assert np.asarray(b["x"]).shape == (4, 3)

    def drop(b: dict) -> dict:
        del b["position"]
        return b

    with pytest.raises(RuntimeError, match=r"removed batch\['position'\]"):
        next(iter(pipe.map(drop).to_numpy()))

    def rows(b: dict) -> dict:
        b["row"] = np.zeros_like(b["row"])
        return b

    with pytest.raises(RuntimeError, match=r"replaced batch\['row'\].*Meta\.ROW"):
        next(iter(pipe.map(rows).to_numpy()))
