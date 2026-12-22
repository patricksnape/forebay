"""Common slips raise, or warn, with a message that says what to do."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay


def _dataset(d: Path, n: int = 24) -> forebay.Dataset:
    rows = {"label": np.arange(n) / 2, "x": np.arange(n)}
    return forebay.index.table(str(d), rows, file_columns={}).dataset


def _pipe(ds: forebay.Dataset, batch: int = 4, **plan: Any) -> forebay.Pipeline:
    return forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=batch, seed=0, **plan), forebay.Fields("label", "x")
    )


def test_check_takes_a_label_with_fractions(tmp_path: Path) -> None:
    _pipe(_dataset(tmp_path / "ds")).check()


def test_a_map_that_returns_nothing(tmp_path: Path) -> None:
    def add(batch: dict[str, Any]) -> None:
        batch["y"] = batch["x"] + 1

    pipe = _pipe(_dataset(tmp_path / "ds")).map(add)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"map stage .*add returned None: return the batch"):
        next(iter(pipe.to_numpy()))


def test_an_epoch_without_a_whole_batch(tmp_path: Path) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds", 3), last=forebay.Last.DROP)
    with pytest.raises(ValueError, match=r"holds no whole batch of 4 .*Last\.PARTIAL"):
        list(pipe.epoch(0))


def test_an_epoch_before_the_loaded_state(tmp_path: Path) -> None:
    ds = _dataset(tmp_path / "ds")
    pipe = _pipe(ds)
    list(pipe.epoch(0))
    state = pipe.state_dict()
    again = _pipe(ds)
    again.load_state_dict(state)
    with pytest.warns(UserWarning, match=r"epoch\(0\) ends at step 6.*state is at step 6"):
        next(again.epoch(0))


def test_index_arguments(tmp_path: Path) -> None:
    rows = {"x": [1, 2]}
    with pytest.raises(TypeError, match="manifest_dir, the first argument.*not a dict"):
        forebay.index.table(rows, str(tmp_path / "ds"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a pattern.*manifest_dir, file_paths"):
        forebay.index.files("images/*.jpg", str(tmp_path / "ds"))


def test_a_bin_without_its_index(tmp_path: Path) -> None:
    p = tmp_path / "train.bin"
    np.arange(64, dtype=np.uint16).tofile(p)
    with pytest.raises(FileNotFoundError, match=r"TokenFormat\.RAW"):
        forebay.index.tokens(str(tmp_path / "ds"), str(p))


def test_item_at_of_tuple_batches(tmp_path: Path) -> None:
    plan = forebay.Plan(_dataset(tmp_path / "ds"), global_batch_size=4, seed=0)
    pipe = forebay.Pipeline(plan, forebay.Python(lambda s: (s["row"], 1))).to_numpy()
    with pytest.raises(TypeError, match=r"batches are tuples.*index batch_at\(1\)"):
        pipe.item_at(5)
