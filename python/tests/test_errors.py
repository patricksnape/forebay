"""`forebay.errors`: what a pipeline raises about its data, and `pipe.failed_samples()`."""

from __future__ import annotations

import io
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay.errors import (
    DataError,
    FailedSample,
    ReadFailed,
    Stage,
    StepFailed,
    TooManyFailures,
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Twelve images; those of rows 5 and 9 are not images."""
    d = tmp_path_factory.mktemp("errors")
    paths = []
    for i in range(12):
        b = io.BytesIO()
        Image.fromarray(np.full((16, 16, 3), 20 * i, np.uint8)).save(b, "PNG")
        paths.append(str(d / f"{i:02}.png"))
        good = b.getvalue()
        Path(paths[-1]).write_bytes(good if i not in (5, 9) else good[:40] + b"x" * 60)
    forebay.index.table(
        str(d / "ds"),
        {"image": paths, "label": list(range(12))},
        file_columns={"image": forebay.index.File()},
    )
    return str(d / "ds")


def _pipe(ds: str, **kw: object) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=2, seed=0, shuffle=forebay.Shuffle.NONE
    )
    return (
        forebay.Pipeline(plan, forebay.Image("image", name="photo"))
        .transform(forebay.Resize((8, 8)))
        .to_numpy(**kw)  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("prefetch", [0, 2])
def test_too_many_failures_names_every_sample(ds: str, prefetch: int) -> None:
    tuning = forebay.Tuning(loader=forebay.tuning.Loader(prefetch=prefetch))
    pipe = _pipe(ds, max_failures=1, tuning=tuning)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(TooManyFailures, match="max_failures=1") as e:
            list(pipe.epoch(0))
    err = e.value
    assert (err.failed, err.delivered) == (2, 10)
    assert [(s.step, s.row, s.source, s.stage) for s in err.samples] == [
        (2, 5, "photo", Stage.DECODE),
        (4, 9, "photo", Stage.DECODE),
    ]
    assert [Path(s.path or "").name for s in err.samples] == ["05.png", "09.png"]
    for s in err.samples:
        assert s.reason and str(s) in str(err)
    # The refused step's failures are listed too.
    assert pipe.failed_samples() == err.samples


def test_failed_samples_covers_the_delivered_steps_of_the_last_loop(ds: str) -> None:
    pipe = _pipe(ds)
    assert pipe.failed_samples() == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for step, _ in pipe.epoch(0):
            # Engines read ahead: later steps are not listed yet.
            assert [s.row for s in pipe.failed_samples()] == [r for r in (5, 9) if r // 2 <= step]
        for _ in pipe.steps(start_step=3):
            break
    assert pipe.failed_samples() == []


def test_errors_are_runtime_errors_and_survive_pickling() -> None:
    s = [FailedSample(3, i, "image", Stage.READ, "gone", f"/x/{i}.jpg") for i in range(7)]
    for err in (
        StepFailed("lost", s, 3),
        TooManyFailures("over", s, 7, 90),
        ReadFailed("unreachable", s),
    ):
        assert isinstance(err, DataError) and isinstance(err, RuntimeError)
        again = pickle.loads(pickle.dumps(err))
        assert type(again) is type(err) and str(again) == str(err)
        assert vars(again) == vars(err)
        assert "row 0, 'image' (/x/0.jpg): read failed: gone" in str(err)
        assert str(err).endswith("and 2 more")


def test_a_python_function_s_error_keeps_its_type_and_names_the_row(ds: str) -> None:
    def fn(s: forebay.python_stage.Sample) -> dict[str, int]:
        if s["row"] == 3:
            raise KeyError("no such key")
        return {"x": s["row"]}

    pipe = forebay.Pipeline(_pipe(ds).plan, forebay.Python(fn, columns=())).to_numpy()
    with pytest.raises(KeyError, match="no such key") as e:
        list(pipe.epoch(0))
    assert any("row 3" in n for n in e.value.__notes__)
    # The traceback reaches the function.
    assert e.traceback[-1].name == "fn"


def test_a_table_read_of_some_columns_equals_the_whole_read(tmp_path: Path) -> None:
    """The paths of failed samples are read by column, wherever the column is in the table."""
    from forebay import _table

    cols = {"a": np.arange(4), "b": np.arange(4) * 2.5, "c": ["w", "x", "y", "z"], "d": np.ones(4)}
    p = tmp_path / "t.arrow"
    p.write_bytes(_table.encode(cols))
    whole = _table.read(str(p))
    for names in (["c"], ["b", "d"], ["d", "a"], []):
        got = _table.read(str(p), columns=names)
        assert set(got) == set(names)
        for n in names:
            assert _table.tolist(got[n]) == _table.tolist(whole[n]) == list(cols[n])


def test_a_column_that_is_not_stored_is_named(ds: str) -> None:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=4)
    sized = forebay.Pipeline(plan, forebay.Image("label")).transform(forebay.Resize((8, 8)))
    for pipe in (forebay.Pipeline(plan, forebay.Image("label")), sized):
        with pytest.raises((ValueError, RuntimeError), match=r"'label' .*that do: 'image'"):
            next(iter(pipe.to_numpy().steps()))


@pytest.mark.parametrize("suffix, what", [("bmp", "a BMP image"), ("gif", "a GIF image")])
def test_an_image_of_an_unknown_format_is_named(tmp_path: Path, suffix: str, what: str) -> None:
    files = [str(tmp_path / f"{i}.{suffix}") for i in range(2)]
    for f in files:
        Image.new("RGB", (8, 8)).save(f)
    forebay.index.table(
        str(tmp_path / "ds"), {"image": files}, file_columns={"image": forebay.index.File()}
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2)
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((4, 4)))
    with pytest.raises(StepFailed, match=f"{what}, not a JPEG, PNG"):
        next(pipe.to_numpy().steps())


def test_normalize_takes_one_number_per_channel() -> None:
    with pytest.raises(TypeError, match=r"Normalize\(mean=\): one number per channel"):
        forebay.Normalize(0.5, 0.5)  # type: ignore[arg-type]
