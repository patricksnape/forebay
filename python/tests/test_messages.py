"""Common slips raise, or warn, with a message that says what to do."""

from __future__ import annotations

import functools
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
        next(pipe.to_numpy().steps())


def test_an_epoch_without_a_whole_batch(tmp_path: Path) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds", 3), last=forebay.Last.DROP)
    with pytest.raises(ValueError, match=r"holds no whole batch of 4 .*Last\.PARTIAL"):
        pipe.epoch(0)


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


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("global_batch_size", 32.0, TypeError, "a whole number, not float"),
        ("seed", "0", TypeError, "a whole number, not str"),
        ("seed", -1, ValueError, r"from 0 to 2\*\*64 - 1"),
        ("window", 64, TypeError, "expected forebay.StorageWindow or None"),
    ],
)
def test_plan_arguments(
    tmp_path: Path, field: str, value: Any, error: type[Exception], message: str
) -> None:
    ds = _dataset(tmp_path / "ds")
    with pytest.raises(error, match=message):
        forebay.Plan(ds, **{field: value})
    assert forebay.Plan(ds, global_batch_size=np.int64(4), seed=np.int32(1)).steps(0) == 6


def test_a_plan_of_an_indexing_result(tmp_path: Path) -> None:
    indexed = forebay.index.table(str(tmp_path / "ds"), {"x": [1, 2]})
    with pytest.raises(TypeError, match=r"indexed\.dataset"):
        forebay.Plan(indexed)  # type: ignore[arg-type]


def test_what_is_not_a_transform(tmp_path: Path) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds"))
    for op, message in (
        ([forebay.HFlip()], r"one by one, \.transform\(a, b\)"),
        (forebay.HFlip, r"pass an instance, HFlip\(\.\.\.\)"),
        (lambda b: b, r"\.map\(fn\)"),
    ):
        with pytest.raises(TypeError, match=message):
            pipe.transform(op)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"RandAugment\(ops=\): \['Rotat'\]: choose from"):
        forebay.RandAugment(ops=("Rotat",))


def test_counts_from_zero(tmp_path: Path) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds"))
    for call in (
        lambda: pipe.epoch(-1),
        lambda: pipe.steps(-1),
        lambda: pipe.batch_at(-1),
        lambda: pipe.item_at(-1),
    ):
        with pytest.raises(ValueError, match="counted from 0, so not -1"):
            call()


@pytest.mark.parametrize("method", ["to_torch", "to_jax", "to_dlpack", "to_numpy"])
def test_output_arguments(tmp_path: Path, method: str) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds"))
    out = functools.partial(getattr(pipe, method), "cpu")
    loader = forebay.tuning.Loader(threads=2)
    for kw, error, message in (
        ({"tuning": loader}, TypeError, r"tuning=\): .*pass forebay\.Tuning\(loader=\.\.\.\)"),
        ({"max_failures": -1}, ValueError, r"max_failures=\): 0 or more, not -1"),
        ({"max_failures": "a"}, TypeError, r"max_failures=\): a whole number, not str"),
        ({"max_failure_rate": 5}, ValueError, r"max_failure_rate=\): from 0 to 1, not 5"),
        ({"max_failure_rate": "a"}, TypeError, r"max_failure_rate=\): a number, not str"),
    ):
        with pytest.raises(error, match=rf"^{method}\({message}"):
            out(**kw)


def test_a_device_that_is_not_there(tmp_path: Path) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds")).to_dlpack(99)
    with pytest.raises(RuntimeError, match=r"cuda:99, and .*\.to_torch\(\"cpu\"\)"):
        next(pipe.epoch(0))


def test_states_of_another_object(tmp_path: Path) -> None:
    pipe = _pipe(_dataset(tmp_path / "ds"))
    epochs = forebay.Epochs(pipe)
    with pytest.raises(ValueError, match=r"a forebay\.Epochs state: load it with Epochs"):
        pipe.load_state_dict(epochs.state_dict())
    with pytest.raises(ValueError, match="not a state from Epochs.state_dict"):
        epochs.load_state_dict(pipe.state_dict())
    with pytest.raises(TypeError, match=r"Epochs\(pipe\): expected forebay\.Pipeline"):
        forebay.Epochs(pipe.plan)  # type: ignore[arg-type]


def test_a_directory_is_not_a_dataset(tmp_path: Path) -> None:
    for call in (
        lambda: forebay.attributes("data/ds"),  # type: ignore[call-overload]
        lambda: forebay.row_keys("data/ds"),  # type: ignore[arg-type]
        lambda: forebay.annotations.annotate("data/ds", "a"),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError, match=r"open a directory as forebay\.Dataset"):
            call()


def test_tune_takes_a_pipeline(tmp_path: Path) -> None:
    plan = forebay.Plan(_dataset(tmp_path / "ds"), global_batch_size=4)
    with pytest.raises(TypeError, match=r"tune\(pipe\): a forebay\.Pipeline, not Plan"):
        forebay.tune(plan)  # type: ignore[arg-type]
