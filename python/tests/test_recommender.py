"""A recommender's Parquet table, indexed in place with `forebay.index.table` and read with `forebay.Fields`: int64 IDs
past 2**53, nullable integer, float and categorical features, and a ragged history list, exact through delivery,
previews and resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay._outputs import validate
from forebay.keys import is_null_of, length_of, offsets_of

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

N = 64
FIELDS = ("user_id", "item_id", "age", "score", "country", "history")


def _user(i: int) -> int | None:
    return None if i % 9 == 4 else 2**53 + i


def _age(i: int) -> int | None:
    return None if i % 3 == 1 else 20 + i


def _score(i: int) -> float | None:
    return None if i % 4 == 2 else i / 4


def _country(i: int) -> str | None:
    return None if i % 6 == 5 else ("ch", "de", "fr")[i % 3]


def _history(i: int) -> list[int] | None:
    """Missing every 7th row, empty every 5th, else up to four item IDs past 2**60."""
    if i % 7 == 3:
        return None
    return [] if i % 5 == 0 else [2**60 + 10 * i + k for k in range(i % 4 + 1)]


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    d = tmp_path_factory.mktemp("recommender")
    rows = range(N)
    t = pa.table(
        {
            "user_id": pa.array([_user(i) for i in rows], pa.int64()),
            "item_id": pa.array([2**62 + i for i in rows], pa.int64()),
            "age": pa.array([_age(i) for i in rows], pa.int64()),
            "score": pa.array([_score(i) for i in rows], pa.float64()),
            "country": pa.array([_country(i) for i in rows]),
            "history": pa.array([_history(i) for i in rows], pa.list_(pa.int64())),
        }
    )
    pq.write_table(t, str(d / "interactions.parquet"))
    return forebay.index.table(
        str(d), rows_path=str(d / "interactions.parquet"), key="item_id"
    ).dataset


def _pipe(
    ds: forebay.Dataset, last: forebay.Last = forebay.Last.PARTIAL, world: int = 1, rank: int = 0
) -> forebay.Pipeline:
    plan = forebay.Plan(
        ds, global_batch_size=8 * world, seed=2, last=last, world_size=world, rank=rank
    )
    return forebay.Pipeline(plan, forebay.Fields(*FIELDS)).to_numpy()


def _check(b: dict[str, Any], countries: list[Any]) -> None:
    rows = np.asarray(b["row"]).tolist()
    assert b["user_id"].dtype == np.int64 and b["item_id"].dtype == np.int64
    for i, r in enumerate(rows):
        u = _user(r)
        assert bool(b[is_null_of("user_id")][i]) == (u is None)
        assert int(b["user_id"][i]) == (0 if u is None else u)  # (exact: past float64's 2**53)
        assert int(b["item_id"][i]) == 2**62 + r
        a = _age(r)
        assert bool(b[is_null_of("age")][i]) == (a is None) and int(b["age"][i]) == (
            0 if a is None else a
        )
        s = _score(r)
        assert np.isnan(b["score"][i]) if s is None else b["score"][i] == s
        c = int(b["country"][i])
        assert (c == -1) if _country(r) is None else countries[c] == _country(r)
    off = np.asarray(b[offsets_of("history")])
    assert off[0] == 0 and len(off) == len(rows) + 1
    np.testing.assert_array_equal(b[length_of("history")], np.diff(off))
    for i, r in enumerate(rows):
        assert b["history"][off[i] : off[i + 1]].tolist() == (
            _history(r) or []
        )  # (a missing list is empty)


def test_ids_nulls_and_histories_are_exact_and_declared(table: forebay.Dataset) -> None:
    pipe = _pipe(table)
    countries = pipe.plan.attributes().names["country"]
    seen: list[int] = []
    for _, b in pipe.epoch(0):
        assert validate(pipe._outputs(), b) == []
        assert b["history"].dtype == np.int64
        _check(b, countries)
        seen += np.asarray(b["row"]).tolist()
    assert sorted(seen) == list(range(N))


def test_preview_equals_delivery_and_item_at_cuts_the_history(table: forebay.Dataset) -> None:
    pipe = _pipe(table)
    got = list(pipe.epoch(0))
    for step in (0, len(got) - 1):
        want, b = got[step][1], pipe.batch_at(step)
        assert want.keys() == b.keys()
        for k in want:
            np.testing.assert_array_equal(np.asarray(want[k]), np.asarray(b[k]), err_msg=k)
    pos = int(got[1][1]["position"][3])
    item = pipe.item_at(pos)
    r = int(item["row"])
    assert item["history"].tolist() == (_history(r) or [])
    np.testing.assert_array_equal(item[offsets_of("history")], [0, len(_history(r) or [])])


def test_resume_and_two_ranks_deliver_the_straight_rows(table: forebay.Dataset) -> None:
    straight = [b for _, (s, b) in zip(range(5), _pipe(table, last=forebay.Last.WRAP).steps())]
    first = _pipe(table, last=forebay.Last.WRAP)
    it = first.steps()
    next(it), next(it)
    state = first.state_dict()
    it.close()
    again = _pipe(table, last=forebay.Last.WRAP)
    again.load_state_dict(state)
    resumed = [b for _, (s, b) in zip(range(3), again.steps())]
    for a, b in zip(resumed, straight[2:]):
        for k in a:
            np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)
    countries = first.plan.attributes().names["country"]
    for rank in range(2):
        two = _pipe(table, last=forebay.Last.WRAP, world=2, rank=rank)
        _, b = next(iter(two.steps()))
        _check(b, countries)


def test_an_empty_int64_list_keeps_the_column_int64(tmp_path: Path) -> None:
    rows = {"x": [1, 2, 3], "ids": [[], [2**60 + 1], None]}
    ds = forebay.index.table(str(tmp_path), rows, file_columns={}).dataset
    b = (
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE),
            forebay.Fields("ids"),
        )
        .to_numpy()
        .batch_at(0)
    )
    assert b["ids"].dtype == np.int64 and b["ids"].tolist() == [2**60 + 1]
    np.testing.assert_array_equal(b[offsets_of("ids")], [0, 0, 1, 1])
