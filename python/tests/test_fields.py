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


@pytest.mark.filterwarnings("ignore:forebay. oversampling costs reads")
def test_a_declared_category_is_an_attribute_however_many_values_differ(tmp_path: Path) -> None:
    """writer.Category() makes a string column an attribute with every value distinct; writer.Text() keeps one out."""
    from forebay.tools import _manifest as M

    n = 8
    rows = {"x": [np.zeros(1, np.int64)] * n, "speaker": [f"s{i}" for i in range(n)], "caption": ["a", "b"] * (n // 2),
            "note": [f"n{i}" for i in range(n)], "kind": ["p", "q"] * (n // 2)}
    schema = {"x": writer.Tensor(forebay.DType.INT64, (1,)), "speaker": writer.Category(), "caption": writer.Text(),
              "note": str, "kind": str}
    with writer.Writer(str(tmp_path / "w"), schema) as w:
        w.write(rows)
    looped = forebay.index.from_loader(str(tmp_path / "l"), [{k: v[i] for k, v in rows.items()} for i in range(n)],
                                       schema).dataset
    for d in (forebay.Dataset(str(tmp_path / "w")), looped):
        meta = M.read_meta(M.manifest_path(d.uri + "/_forebay"))
        assert "speaker" in meta["category_columns"] and "caption" in meta["text_columns"]
        a = forebay.attributes(d)
        assert a.names["speaker"] == [f"s{i}" for i in range(n)] and a["speaker"].tolist() == list(range(n))
        assert "caption" not in a.keys() and "note" not in a.keys()  # (forced text; mostly distinct: text)
        assert a.names["kind"] == ["p", "q"]  # (str: a category when at most half the values differ)
        plan = forebay.Plan(d, global_batch_size=2, shuffle=forebay.Shuffle.NONE,
                            where="speaker == 's3' or speaker == 's5'")
        _, b = next(iter(forebay.Pipeline(plan).fields("speaker").to_numpy()))
        assert b["speaker"].dtype == np.int64 and sorted(b["speaker"].tolist()) == [3, 5]
        plan = forebay.Plan(d, global_batch_size=n + 2, seed=0, weights=forebay.Mixture("speaker", repeat={"s0": 3}))
        _, b = next(iter(forebay.Pipeline(plan).fields("speaker").to_numpy()))
        assert sorted(b["speaker"].tolist()) == [0, 0, 0, *range(1, n)]


def test_union_keeps_each_columns_written_dtype(tmp_path: Path) -> None:
    """A union's number and bool columns keep their dtypes; where the members differ, NumPy's result_type."""
    from forebay.tools import _manifest as M
    from forebay.tools.union import union

    def part(name: str, mix: type, k: int) -> str:
        schema = {"t": writer.Blob(), "i32": np.int32, "u8": np.uint8, "f32": np.float32, "flag": np.bool_, "mix": mix}
        with writer.Writer(str(tmp_path / name), schema) as w:
            w.write({"t": [b"x"] * 3, "i32": [-(2**31) + k, 7, 2**31 - 1], "u8": [k, 200, 255],
                     "f32": [0.5 + k, 1.25, -2.0], "flag": [True, False, k == 1], "mix": [k, 2, 3]})
        return str(tmp_path / name)

    out = str(tmp_path / "u")
    union(out, [part("a", np.int32, 0), part("b", np.int16, 1)], names=["a", "b"])
    meta = M.read_meta(M.manifest_path(out + "/_forebay"))
    want = {"i32": "int32", "u8": "uint8", "f32": "float32", "flag": "bool", "mix": "int32"}
    assert {c: meta["dtypes"][c] for c in want} == want
    plan = forebay.Plan(forebay.Dataset(out), global_batch_size=6, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(forebay.Pipeline(plan).fields(*want).to_numpy()))
    assert {c: b[c].dtype.name for c in want} == want
    assert b["i32"].tolist() == [-(2**31), 7, 2**31 - 1, -(2**31) + 1, 7, 2**31 - 1]
    assert b["u8"].tolist() == [0, 200, 255, 1, 200, 255]
    assert b["flag"].tolist() == [True, False, False, True, False, True]
    np.testing.assert_array_equal(b["f32"], np.asarray([0.5, 1.25, -2.0, 1.5, 1.25, -2.0], np.float32))


def _no_blobs(tmp_path: Path) -> forebay.Dataset:
    """A dataset of N rows whose blob objects are deleted: only its manifest is left."""
    import shutil

    d = forebay.index.from_loader(str(tmp_path / "gone"), [_row(i) for i in range(N)], _SCHEMA).dataset
    shutil.rmtree(tmp_path / "gone" / "data")
    return d


@pytest.mark.parametrize("window", [None, forebay.StorageWindow()])
def test_fields_alone_read_no_blob(tmp_path: Path, window: forebay.StorageWindow | None) -> None:
    d = _no_blobs(tmp_path)
    plan = forebay.Plan(d, global_batch_size=4, seed=2, last=forebay.Last.PARTIAL, window=window)
    pipe = forebay.Pipeline(plan).fields("near53", "small").to_numpy()
    assert not [u for u in pipe.resources().uses if "arena" in u.what]  # (nothing is read: no read buffers)
    rows = []
    for _, b in pipe.epoch(0):
        np.testing.assert_array_equal(b["near53"], 2**53 + np.asarray(b["row"]))
        rows += np.asarray(b["row"]).tolist()
    assert sorted(rows) == list(range(N))
    view = pipe.plan_view(steps=2, start=0)
    assert np.asarray(view.samples["row"]).tolist() == rows
    assert int(pipe.item_at(int(np.asarray(view.samples["position"])[3]))["near53"]) == 2**53 + rows[3]
    it = iter(pipe)
    next(it)
    state = pipe.state_dict()
    want = [np.asarray(next(it)[1]["row"]).tolist() for _ in range(2)]
    it.close()
    again = forebay.Pipeline(plan).fields("near53", "small").to_numpy()
    again.load_state_dict(state)
    it = iter(again)
    assert [np.asarray(next(it)[1]["row"]).tolist() for _ in range(2)] == want
    it.close()


def test_fields_alone_fetch_nothing_from_a_remote_dataset(tmp_path: Path) -> None:
    """Over HTTP, with a disk cache of the dataset's reads, a fields-only pipeline sends no GET for a blob."""
    import threading
    import time

    from test_plan_view_transport import _Server

    rng = np.random.default_rng(0)
    with writer.Writer(str(tmp_path / "ds"), {"t": writer.Blob(), "label": np.int64}, group_rows=16) as w:
        w.write({"t": [rng.bytes(4096) for _ in range(256)], "label": list(range(256))})
    srv = _Server(str(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/ds"
        tuning = forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=str(tmp_path / "cache")))
        pipe = (forebay.Pipeline(forebay.Plan(forebay.Dataset(url), global_batch_size=16, seed=0)).fields("label")
                .tuned(tuning).to_numpy())
        assert not [u for u in pipe.resources().uses if u.lane == "cache"]
        it = iter(pipe)
        for _ in range(8):
            _, b = next(it)
            np.testing.assert_array_equal(b["label"], b["row"])
        time.sleep(1.0)  # (time for any read-ahead to start)
        it.close()
        with srv.lock:
            assert srv.media == []
    finally:
        srv.shutdown()
