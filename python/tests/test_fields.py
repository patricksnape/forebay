"""Pipeline.fields: each column delivered in the dtype it was written with, and a pipeline of fields alone."""
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer

N = 6
_SCHEMA = {"x": writer.Tensor(forebay.DType.INT64, (None,)), "near24": np.int64, "near53": np.int64,
           "small": np.int32, "f64": np.float64, "f32": np.float32, "flag": np.bool_, "u8": np.uint8,
           "u32": np.uint32, "ts": np.int64, "maybe": np.int64}
_NAMES = list(_SCHEMA)[1:]


def _row(i: int) -> dict:
    return {"x": np.arange(1 + i, dtype=np.int64), "near24": 2**24 + i, "near53": 2**53 + i, "small": -3 + i,
            "f64": 0.1 + i, "f32": 0.5 + i, "flag": i % 2 == 0, "u8": 250 + i % 6, "u32": 2**32 - 1 - i,
            "ts": 1_700_000_000_123_456_789 + i, "maybe": None if i == 2 else 2**24 + i}


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    d = tmp_path_factory.mktemp("fields")
    return forebay.index.from_loader(str(d / "ds"), [_row(i) for i in range(N)], _SCHEMA).dataset


def _expected() -> dict[str, np.ndarray]:
    rows = [_row(i) for i in range(N)]
    out = {c: np.asarray([r[c] for r in rows], dt) for c, dt in _SCHEMA.items() if c not in ("x", "maybe", "u32")}
    out["u32"] = np.asarray([r["u32"] for r in rows], np.int64)  # (uint32 widens to int64)
    out["maybe"] = np.asarray([np.nan if r["maybe"] is None else r["maybe"] for r in rows], np.float64)
    return out


def _plan(ds: forebay.Dataset, **kw: object) -> forebay.Plan:
    return forebay.Plan(ds, global_batch_size=N, shuffle=forebay.Shuffle.NONE, **kw)  # type: ignore[arg-type]


def _check(b: dict, rows: np.ndarray) -> None:
    want = _expected()
    for c in _NAMES:
        got = np.asarray(b[c])
        assert got.dtype == want[c].dtype, (c, got.dtype, want[c].dtype)
        np.testing.assert_array_equal(got, want[c][rows], err_msg=c)


def test_fields_keep_the_written_dtype_beside_a_lane(ds: forebay.Dataset) -> None:
    pipe = (forebay.Pipeline(_plan(ds)).tensor("x", forebay.DType.INT64, (N,), ragged=True)
            .fields(*_NAMES).to_numpy())
    _, b = next(iter(pipe))
    _check(b, np.asarray(b["row"]))
    assert b["near24"].tolist() == [2**24 + i for i in range(N)]  # (adjacent IDs past float32's 2**24 stay apart)
    assert b["near53"].tolist() == [2**53 + i for i in range(N)]  # (and past float64's 2**53)


def test_fields_alone_are_the_batch(ds: forebay.Dataset) -> None:
    pipe = forebay.Pipeline(_plan(ds)).fields(*_NAMES).to_numpy()
    assert "fields(" in repr(pipe)
    _, b = next(iter(pipe))
    np.testing.assert_array_equal(b["row"], np.arange(N))
    for k in ("position", "epoch", "draw"):
        assert np.asarray(b[k]).dtype == np.int64 and len(b[k]) == N
    assert b["failures"] == 0
    _check(b, np.arange(N))


def test_fields_alone_keep_their_dtypes_as_torch_tensors(ds: forebay.Dataset) -> None:
    torch = pytest.importorskip("torch")
    _, b = next(iter(forebay.Pipeline(_plan(ds)).fields(*_NAMES).to_torch("cpu")))
    assert b["near53"].dtype == torch.int64 and b["small"].dtype == torch.int32
    assert b["flag"].dtype == torch.bool and b["f64"].dtype == torch.float64
    _check({k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in b.items()}, np.arange(N))
    _, b = next(iter(forebay.Pipeline(_plan(ds)).tensor("x", forebay.DType.INT64, (N,), ragged=True)
                     .fields(*_NAMES).to_torch("cpu")))
    assert b["near53"].dtype == torch.int64 and b["small"].dtype == torch.int32 and b["flag"].dtype == torch.bool
    _check({k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in b.items()}, np.asarray(b["row"]))


def test_fields_alone_follow_the_plan_over_epochs(ds: forebay.Dataset) -> None:
    plan = forebay.Plan(ds, global_batch_size=4, seed=3, last=forebay.Last.PARTIAL)
    pipe = forebay.Pipeline(plan).fields("near53", "small").to_numpy()
    assert pipe.steps_per_epoch(0) == 2
    seen = []
    for e in range(3):
        rows = []
        for _, b in pipe.epoch(e):
            assert (np.asarray(b["epoch"]) == e).all()
            np.testing.assert_array_equal(b["near53"], 2**53 + np.asarray(b["row"]))
            assert b["small"].dtype == np.int32
            rows += np.asarray(b["row"]).tolist()
        assert sorted(rows) == list(range(N)) and len(rows) == N  # (PARTIAL: the last batch holds the 2 left)
        seen.append(rows)
    assert seen[0] != seen[1]  # (each epoch its own order)
    # The plan's view and item_at agree with the batches.
    view = pipe.plan_view(steps=2, start=0)
    assert np.asarray(view.samples["row"]).tolist() == seen[0]
    assert int(pipe.item_at(int(np.asarray(view.samples["position"])[1]))["near53"]) == 2**53 + seen[0][1]


def test_fields_alone_resume(ds: forebay.Dataset) -> None:
    plan = forebay.Plan(ds, global_batch_size=2, seed=1)
    pipe = forebay.Pipeline(plan).fields("near24").to_numpy()
    it = iter(pipe)
    next(it)
    state = pipe.state_dict()
    want = [np.asarray(next(it)[1]["row"]).tolist() for _ in range(3)]
    it.close()
    again = forebay.Pipeline(plan).fields("near24").to_numpy()
    again.load_state_dict(state)
    it = iter(again)
    assert [np.asarray(next(it)[1]["row"]).tolist() for _ in range(3)] == want
    it.close()


def test_a_lane_after_fields_takes_them(ds: forebay.Dataset) -> None:
    pipe = forebay.Pipeline(_plan(ds)).fields("near53").tensor("x", forebay.DType.INT64, (N,), ragged=True).to_numpy()
    assert "fields(" not in repr(pipe)
    _, b = next(iter(pipe))
    assert "x" in b
    np.testing.assert_array_equal(b["near53"], 2**53 + np.asarray(b["row"]))


def test_a_table_without_blobs(tmp_path: Path) -> None:
    rows = [{"customer": 2**24 + i, "amount": 0.1 + i} for i in range(5)]
    d = forebay.index.from_loader(str(tmp_path / "t"), rows, {"customer": np.int64, "amount": np.float64}).dataset
    _, b = next(iter(forebay.Pipeline(forebay.Plan(d, global_batch_size=5, shuffle=forebay.Shuffle.NONE))
                     .fields("customer", "amount").to_numpy()))
    assert b["customer"].dtype == np.int64 and b["customer"].tolist() == [2**24 + i for i in range(5)]
    np.testing.assert_array_equal(b["amount"], 0.1 + np.arange(5))


def test_categories_are_codes_and_integer_labels_their_values(tmp_path: Path) -> None:
    rows = [{"x": np.zeros(1, np.int64), "kind": "ab"[i % 2], "label": 10 * (i % 3), "camera_id": 7 + i % 2}
            for i in range(6)]
    schema = {"x": writer.Tensor(forebay.DType.INT64, (1,)), "kind": str, "label": np.int64, "camera_id": np.int32}
    d = forebay.index.from_loader(str(tmp_path / "c"), rows, schema).dataset
    _, b = next(iter(forebay.Pipeline(forebay.Plan(d, global_batch_size=6, shuffle=forebay.Shuffle.NONE))
                     .fields("kind", "label", "camera_id").to_numpy()))
    assert b["kind"].dtype == np.int64 and b["kind"].tolist() == [0, 1] * 3
    assert b["label"].dtype == np.int64 and b["label"].tolist() == [0, 10, 20] * 2
    assert b["camera_id"].dtype == np.int32 and b["camera_id"].tolist() == [7, 8] * 3


def test_the_written_dtype_survives_priming(ds: forebay.Dataset, tmp_path: Path) -> None:
    forebay.prime(ds, str(tmp_path / "p"))
    a = forebay.attributes(forebay.Dataset(str(tmp_path / "p")))
    assert a.stored["small"].dtype == np.int32 and a.stored["near53"].dtype == np.int64
    assert a.stored["flag"].dtype == np.bool_


def test_python_stage_samples_carry_the_written_values(ds: forebay.Dataset) -> None:
    pipe = forebay.Pipeline(_plan(ds)).python(lambda s: {"v": s["near53"]}, columns=["x"]).fields("near53")
    _, b = next(iter(pipe))
    assert np.asarray(b["v"]).tolist() == [2**53 + i for i in np.asarray(b["row"]).tolist()]


def test_raw_bytes_alone_carry_the_fields(ds: forebay.Dataset) -> None:
    _, b = next(iter(forebay.Pipeline(_plan(ds)).raw_bytes("x").fields("near53", "small").to_numpy()))
    assert len(b["x"]) == N
    np.testing.assert_array_equal(b["near53"], 2**53 + np.asarray(b["row"]))
    assert b["small"].dtype == np.int32
