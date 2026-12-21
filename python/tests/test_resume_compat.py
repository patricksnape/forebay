"""Resume compatibility: a state is bound to a versioned digest of the plan's parts (the dataset's rows, sampling
rules, bucket mapping, batch costs and limits, epoch tail and failure policy). Changing any one part refuses the
state and names that part; runtime tuning changes none of them."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import _resume
from forebay._resume import Part


def _rows(p: forebay.Pipeline, n: int) -> list[tuple[int, list[int]]]:
    it = p.steps()
    out = []
    try:
        for step, b in it:
            out.append((step, [int(x) for x in b["row"]]))
            if len(out) == n:
                break
    finally:
        it.close()
    return out


def _table(root: Path, n: int, base: int = 0) -> str:
    rows = []
    for i in range(n):
        p = root / f"{i:03d}.bin"
        p.write_bytes(bytes([base + i]) * 8)
        rows.append({"blob": str(p), "label": i % 4})
    forebay.index.table(str(root), rows, file_columns={"blob": forebay.index.File()})
    return str(root)


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _table(tmp_path_factory.mktemp("table"), 40)


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Twelve clips of 250 to 525 ms."""
    import wave

    d = tmp_path_factory.mktemp("clips")
    paths, durations = [], []
    for i in range(12):
        p = d / f"{i}.wav"
        frames = 2000 + 200 * (i % 4)
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes((np.sin(np.arange(frames) / (9 + i)) * 8000).astype(np.int16).tobytes())
        paths.append(str(p))
        durations.append(frames / 8000)
    forebay.index.table(
        str(d / "ds"),
        {"audio": paths, "duration": durations, "label": [0] * 12},
        file_columns={"audio": forebay.index.File()},
    )
    return str(d / "ds")


def _python(
    ds: str,
    seed: int = 3,
    last: forebay.Last = forebay.Last.WRAP,
    batch: int = 4,
    on_error: forebay.OnError = forebay.OnError.RAISE,
    shuffle: Any = forebay.Shuffle.GLOBAL,
    tuning: forebay.Tuning | None = None,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=batch, seed=seed, last=last, shuffle=shuffle
    )
    p = forebay.Pipeline(
        plan, forebay.Python(lambda s: {"row": np.int64(s["row"])}, on_error=on_error)
    )
    return p.tuned(tuning) if tuning is not None else p


def _audio(
    ds: str,
    buckets: tuple[float, ...] | None = (0.3,),
    seconds: float = 1.0,
    max_seconds: float = 0.5,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=4,
        seed=1,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.Spans(max_seconds=max_seconds),
        batching=forebay.Budget(
            seconds=seconds, buckets=None if buckets is None else list(buckets)
        ),
    )
    return forebay.Pipeline(plan, forebay.Audio(rate=8000)).to_numpy()


def _refused(state: dict[str, Any], other: forebay.Pipeline, part: Part, field: str) -> None:
    with pytest.raises(ValueError, match="different plan") as e:
        other.load_state_dict(state)
    msg = str(e.value)
    assert f"({part.value}" in msg or f", {part.value}" in msg, msg
    assert f"{field}:" in msg, msg


CHANGES: dict[str, tuple[Callable[[str], forebay.Pipeline], Part, str]] = {
    "seed": (lambda ds: _python(ds, seed=4), Part.SAMPLING, "seed"),
    "shuffle": (lambda ds: _python(ds, shuffle=forebay.Shuffle.NONE), Part.SAMPLING, "shuffle"),
    "batch": (lambda ds: _python(ds, batch=8), Part.LIMITS, "global_batch_size"),
    "tail": (lambda ds: _python(ds, last=forebay.Last.DROP), Part.TAIL, "last"),
    "failures": (
        lambda ds: _python(ds, on_error=forebay.OnError.REPLACE),
        Part.FAILURES,
        "failures",
    ),
}


@pytest.mark.parametrize("change", list(CHANGES))
def test_changing_one_part_refuses_the_state_and_names_it(table: str, change: str) -> None:
    p = _python(table)
    _rows(p, 2)
    state = dict(p.state_dict())
    make, part, field = CHANGES[change]
    _refused(state, make(table), part, field)


def test_other_rows_refuse_the_state(table: str, tmp_path: Path) -> None:
    state = dict(_python(table).state_dict())
    _refused(state, _python(_table(tmp_path, 40, base=100)), Part.DATASET, "dataset")


@pytest.mark.parametrize(
    ("make", "part", "field"),
    [
        (lambda ds: _audio(ds, buckets=(0.4,)), Part.BUCKETS, "audio_buckets"),
        (lambda ds: _audio(ds, seconds=1.5), Part.COSTS, "audio_budget"),
        (lambda ds: _audio(ds, max_seconds=0.6), Part.LIMITS, "audio_max_seconds"),
    ],
)
def test_bucket_mapping_costs_and_limits_bind_the_state(
    clips: str, make: Callable[[str], forebay.Pipeline], part: Part, field: str
) -> None:
    p = _audio(clips)
    _rows(p, 1)
    state = dict(p.state_dict())
    _refused(state, make(clips), part, field)
    same = _audio(clips)
    same.load_state_dict(state)
    assert _rows(same, 1)[0][0] == 1


def test_tuning_changes_no_part(table: str) -> None:
    straight = _rows(_python(table), 5)
    p = _python(table)
    _rows(p, 3)
    state = p.state_dict()
    tuned = _python(
        table,
        tuning=forebay.Tuning(
            python=forebay.tuning.Python(threads=1, lookahead=1),
            loader=forebay.tuning.Loader(threads=1, lookahead=1),
        ),
    )
    tuned.load_state_dict(state)
    assert _rows(tuned, 2) == straight[3:]


def test_a_state_of_another_format_is_refused(table: str) -> None:
    state: dict[str, Any] = dict(_python(table).state_dict())
    assert state["format"] == _resume.FORMAT
    for old in (
        {k: v for k, v in state.items() if k != "format"},
        {**state, "format": _resume.FORMAT + 1},
    ):
        with pytest.raises(ValueError, match=f"checks format {_resume.FORMAT}"):
            _python(table).load_state_dict(old)
    # (without its fingerprint, a state resumes at its step regardless)
    _python(table).load_state_dict(
        {k: v for k, v in state.items() if k not in ("format", "plan", "plan_fields")}
    )


def test_every_fingerprint_field_has_a_part(table: str, clips: str) -> None:
    for p in (_python(table), _audio(clips)):
        _, fields = p._plan_fingerprint()
        assert {_resume.part_of(f) for f in fields} >= {
            Part.DATASET,
            Part.SAMPLING,
            Part.LIMITS,
            Part.TAIL,
        }
