"""Mixtures: where each group's samples fall (`Mixture(spread=)`), each group's passes, and
schedules of shares (`forebay.Schedule`) that carry each group's pass on and resume exactly."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer

M, S = forebay.Mixture, forebay.Schedule
A, B = 3000, 1000


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    """Group "a" of 3,000 rows and "b" of 1,000 (rows 3000 on)."""
    d = tmp_path_factory.mktemp("mix")
    for name, n in (("a", A), ("b", B)):
        writer.write(str(d / name), {"x": np.int64}, [{"x": list(range(n))}])
    parts = [forebay.Dataset(str(d / n)) for n in ("a", "b")]
    return forebay.index.union(str(d / "u"), parts, names=["a", "b"]).dataset


def _pipe(ds: forebay.Dataset, weights: Any, **kw: Any) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=64, seed=0, weights=weights, **kw)
    return forebay.Pipeline(plan, forebay.Fields("dataset")).to_numpy()


def _rows(pipe: forebay.Pipeline, steps: int, start: int = 0) -> list[np.ndarray]:
    out = []
    for s, b in pipe.steps(start_step=start):
        out.append(np.asarray(b["row"]))
        if s + 1 - start == steps:
            break
    return out


def test_an_even_spread_gives_every_batch_its_share_and_a_random_one_each_block(
    rows: forebay.Dataset,
) -> None:
    even = [
        int(np.sum(r >= A)) for r in _rows(_pipe(rows, M("dataset", proportion={"b": 0.25})), 128)
    ]
    assert set(even) == {16}
    random = _pipe(rows, M("dataset", proportion={"b": 0.25}, spread=forebay.Spread.RANDOM))
    got = [int(np.sum(r >= A)) for r in _rows(random, 128)]
    # (a block of 4,096 samples is 64 batches of 64: each holds the share exactly)
    assert len(set(got)) > 3 and sum(got[:64]) == sum(got[64:]) == 1024


def test_each_group_goes_through_whole_passes_of_its_rows(rows: forebay.Dataset) -> None:
    # Half and half: "b" goes through its 1,000 rows three times while "a" goes through 3,000 once.
    pipe = _pipe(rows, M("dataset", proportion={"b": 0.5}))
    got = np.concatenate(_rows(pipe, -(-3 * B * 2 // 64)))
    b = got[got >= A][: 3 * B]
    for k in range(3):
        assert sorted(b[k * B : (k + 1) * B].tolist()) == list(range(A, A + B))
    assert sorted(got[got < A][:A].tolist()) == list(range(A))


def test_where_a_row_is_delivered_and_its_batch_agree_with_the_loop(
    rows: forebay.Dataset,
) -> None:
    pipe = _pipe(rows, M("dataset", proportion={"b": 0.5}, spread=forebay.Spread.RANDOM))
    loop = np.concatenate(_rows(pipe, 2 * (A + B) // 64))
    for row in (0, 2999, 3000, 3999):
        where = pipe.positions_of(row, epochs=[0, 1])
        assert sorted(where) == np.flatnonzero(loop == row).tolist()
    np.testing.assert_array_equal(pipe.batch_at(17)["row"], loop[17 * 64 : 18 * 64])


def test_a_schedule_carries_each_groups_pass_on(rows: forebay.Dataset) -> None:
    sched = S({0: M("dataset", proportion={"b": 0.1}), 40: M("dataset", proportion={"b": 0.5})})
    got = _rows(_pipe(rows, sched), 80)
    per_batch = [int(np.sum(r >= A)) for r in got]
    assert set(per_batch[:40]) <= {6, 7} and set(per_batch[40:]) == {32}
    b = [int(x) for r in got for x in r if x >= A]
    # (256 uses of "b" before the change and 1,280 after: its first pass ends after it, whole)
    assert sorted(b[:B]) == list(range(A, A + B))


def test_a_checkpoint_resumes_under_a_schedule_with_later_phases_added(
    rows: forebay.Dataset,
) -> None:
    phases = {0: M("dataset", proportion={"b": 0.1}), 40: M("dataset", proportion={"b": 0.5})}
    straight = _rows(_pipe(rows, S(phases)), 60)
    first = _pipe(rows, S(phases))
    _rows(first, 30)
    state = first.state_dict()
    later = _pipe(rows, S({**phases, 50: M("dataset", proportion={"b": 0.9})}))
    later.load_state_dict(state)
    resumed = _rows(later, 20, start=30)
    for a, b in zip(resumed, straight[30:50]):
        np.testing.assert_array_equal(a, b)
    changed = _pipe(rows, S({**phases, 20: M("dataset", proportion={"b": 0.9})}))
    with pytest.raises(ValueError, match="different plan"):
        changed.load_state_dict(state)


def test_a_schedule_is_checked_when_the_plan_is_built(rows: forebay.Dataset) -> None:
    with pytest.raises(ValueError, match="first phase starts at step 0"):
        S({10: M("dataset", proportion={"b": 0.5})})
    with pytest.raises(ValueError, match="one attribute and spread"):
        S({0: M("dataset", proportion={"b": 0.5}), 5: M("other", proportion={"x": 0.5})})
    with pytest.raises(ValueError, match="proportion="):
        S({0: M("dataset", proportion={"b": 0.5}), 5: M("dataset", count={"b": 10})})
    with pytest.raises(TypeError, match="a forebay.Mixture"):
        S({0: forebay.Balance("dataset")})  # type: ignore[dict-item]
    sched = S({0: M("dataset", proportion={"b": 0.5}), 5: M("dataset", proportion={"b": 0.2})})
    with pytest.raises(ValueError, match="composes batches its own way"):
        forebay.Plan(rows, global_batch_size=64, weights=sched, shuffle=forebay.StorageWindow())
    with pytest.raises(ValueError, match="one Mixture or Schedule"):
        forebay.Plan(
            rows,
            global_batch_size=64,
            weights=M("dataset", proportion={"b": 0.5}) * M("dataset", repeat={"a": 2}),
        )
    with pytest.raises(TypeError, match="forebay.Spread"):
        M("dataset", proportion={"b": 0.5}, spread="even")  # type: ignore[arg-type]


def test_a_window_plan_keeps_a_mixtures_shares_per_epoch(rows: forebay.Dataset) -> None:
    pipe = _pipe(rows, M("dataset", proportion={"b": 0.5}), shuffle=forebay.StorageWindow())
    got = np.concatenate(_rows(pipe, (A + B) // 64))
    assert abs(np.mean(got >= A) - 0.5) < 0.05


@pytest.fixture(scope="module")
def corpora(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    """Two token corpora: "code" of 25,000 ids from 0 and "web" of 200,000 from 1,000,000."""
    d = tmp_path_factory.mktemp("corpora")
    for name, n, base in (("code", 25_000, 0), ("web", 200_000, 1_000_000)):
        (d / name).mkdir()
        np.save(d / name / "0.npy", (np.arange(n) + base).astype(np.uint32))
    return forebay.index.tokens(
        str(d / "ds"), str(d / "*/*.npy"), fields_from_path=forebay.index.Template("{corpus}/**")
    ).dataset


def _windows(ds: forebay.Dataset, weights: Any, steps: int) -> list[list[tuple[int, int]]]:
    """Each step's code windows as (pass, window)."""
    plan = forebay.Plan(
        ds, global_batch_size=16, seed=0, units=forebay.TokenWindows(32), weights=weights
    )
    out = []
    for s, b in forebay.Pipeline(plan, forebay.Tokens()).to_numpy().steps():
        if s == steps:
            break
        first, passes = np.asarray(b["tokens"])[:, 0], np.asarray(b["source_epoch"])
        out.append([(int(e), int(t) // 32) for t, e in zip(first, passes) if t < 1_000_000])
    return out


@pytest.mark.parametrize(("before", "after"), [(0.2, 0.5), (0.5, 0.2)])
def test_a_token_schedule_carries_each_corpus_pass_on(
    corpora: forebay.Dataset, before: float, after: float
) -> None:
    sched = S(
        {
            0: M("corpus", proportion={"code": before}),
            100: M("corpus", proportion={"code": after}),
        }
    )
    got = _windows(corpora, sched, 200)
    flat = [w for s in got for w in s]
    # (781 code windows a pass: the first whole, the second going on, none twice)
    first = [w for e, w in flat if e == 0]
    assert sorted(first) == list(range(781))
    second = [w for e, w in flat if e == 1]
    assert len(second) == len(set(second)) == len(flat) - 781
    assert {len(s) for s in got[100:]} <= {int(16 * after), int(16 * after) + 1}


def test_a_token_mixture_spreads_evenly_or_at_random(corpora: forebay.Dataset) -> None:
    even = _windows(corpora, M("corpus", proportion={"code": 0.25}), 64)
    assert {len(s) for s in even} == {4}
    spread = forebay.Spread.RANDOM
    random = _windows(corpora, M("corpus", proportion={"code": 0.25}, spread=spread), 256)
    assert len({len(s) for s in random}) > 3
    # (a block of 4,096 samples: 256 batches of 16)
    assert sum(len(s) for s in random) == 1024


def test_a_random_spread_is_the_same_on_every_run(rows: forebay.Dataset) -> None:
    mix = M("dataset", proportion={"b": 0.3}, spread=forebay.Spread.RANDOM)
    for x, y in zip(_rows(_pipe(rows, mix), 20), _rows(_pipe(rows, mix), 20)):
        np.testing.assert_array_equal(x, y)
