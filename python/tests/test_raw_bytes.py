"""Pipeline.raw_bytes: blob columns' bytes per batch, alone or in lockstep with a tensor lane."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer


def _note(r: int) -> bytes:
    return f"row {r};".encode() * (r + 1)


def _plan(tmp_path: Path, seed: int = 0, column: str = "note") -> forebay.Plan:
    with writer.Writer(
        str(tmp_path / "ds"), {column: writer.Blob(), "x": writer.Tensor(np.float32, (2,))}
    ) as w:
        w.write(
            {
                column: [_note(i) for i in range(12)],
                "x": [np.full(2, i, np.float32) for i in range(12)],
            }
        )
    return forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=4, seed=seed)


def test_raw_bytes_alone_deliver_lists_of_bytes(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    seen: list[int] = []
    for _, b in forebay.Pipeline(plan, forebay.Bytes("note")).to_numpy().epoch(0):
        assert isinstance(b["note"], list) and all(isinstance(v, bytes) for v in b["note"])
        assert b["note"] == [_note(int(r)) for r in b["row"]]
        seen += [int(r) for r in b["row"]]
    assert sorted(seen) == list(range(12))


def test_raw_bytes_come_with_the_tensor_lanes_samples(tmp_path: Path) -> None:
    plan = _plan(tmp_path, seed=3)

    # A .map working on the batch's payloads.
    def lengths(b: forebay.Batch) -> forebay.Batch:
        b["note_len"] = np.asarray([len(v) for v in b["note"]])
        return b

    pipe = (
        forebay.Pipeline(
            plan,
            forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(2,)),
            forebay.Bytes("note"),
        )
        .map(lengths)
        .to_numpy()
    )
    for _, b in pipe.epoch(0):
        np.testing.assert_array_equal(b["x"][:, 0], b["row"])
        assert b["note"] == [_note(int(r)) for r in b["row"]]
        np.testing.assert_array_equal(b["note_len"], [len(_note(int(r))) for r in b["row"]])
        assert not any(k.startswith("bytes.") for k in b)


def test_raw_bytes_names_are_checked(tmp_path: Path) -> None:
    plan = _plan(tmp_path, column="row")
    with pytest.raises(ValueError, match="at least one"):
        forebay.Pipeline(plan, forebay.Bytes())
    with pytest.raises(ValueError, match="'row' is a key forebay writes"):
        forebay.Pipeline(
            plan, forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(2,)), forebay.Bytes("row")
        ).to_numpy()
