"""Pipeline.resources(): the allocations each lane reports are the ones it makes.

Knobs move them, and the notes follow the totals."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay.resources import Place


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    d = tmp_path_factory.mktemp("res")
    paths = []
    for i in range(48):
        p = d / f"{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (40, 48, 3), np.uint8)).save(
            p, quality=90
        )
        paths.append(str(p))
    forebay.index.table(
        str(d / "ds"),
        {"image": paths, "label": [i % 3 for i in range(48)]},
        file_columns={"image": forebay.index.File()},
    )
    return str(d / "ds")


@pytest.fixture(scope="module")
def tds(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("res_t") / "ds")
    forebay.writer.write(
        d,
        {"t": forebay.writer.Blob(), "label": np.int64},
        [{"t": [np.full(64, i, np.float32).tobytes() for i in range(48)], "label": np.arange(48)}],
    )
    return d


def _image(ds, tuning=None):
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(ds), global_batch_size=8, seed=0), forebay.Image()
    ).transform(forebay.RandomResizedCrop(32))
    return (p.tuned(tuning) if tuning else p).to_numpy()


def _use(rep, what):
    (u,) = [u for u in rep.uses if u.what == what]
    return u


def test_the_report_is_what_the_lane_allocates(ds):
    pipe = _image(ds)
    rep = pipe.resources()
    staging = _use(rep, "staging regions")
    assert staging.place is Place.HOST and staging.up_front  # (on the CPU: pageable)
    it = iter(pipe)
    next(it)
    (lane,) = [lane for lane in pipe._state["stats"]["lanes"] if hasattr(lane, "counters")]
    assert lane.counters()["staging_bytes"] == staging.bytes
    assert rep.host_total() == sum(
        u.bytes for u in rep.uses if u.place in (Place.HOST, Place.PINNED)
    )
    assert "page cache" in rep.text()


def test_knobs_move_the_allocations(ds, tds):
    rep = _image(ds).resources()
    lean = _image(
        ds,
        forebay.Tuning(
            io=forebay.tuning.IO(read_arena_mb=8), image=forebay.tuning.Image(staging_buffers=2)
        ),
    ).resources()
    assert _use(lean, "read arena").bytes == 8 << 20
    assert _use(lean, "staging regions").bytes < _use(rep, "staging regions").bytes
    tensor = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(tds), global_batch_size=8, seed=0),
        forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(64,)),
    ).tuned(forebay.Tuning(io=forebay.tuning.IO(read_arena_mb=16)))
    assert _use(tensor.to_numpy().resources(), "read arena").bytes == 16 << 20


def test_a_short_place_gets_a_note(ds, monkeypatch):
    import forebay.resources as res

    monkeypatch.setattr(res, "available_ram_bytes", lambda: 1 << 20)
    rep = _image(ds).resources()
    assert any(n.startswith("host memory is short") for n in rep.notes), rep.notes
    assert rep.as_dict()["available"]["host"] == 1 << 20


def _token_pipe(tmp_path, tuning=None):
    np.save(tmp_path / "ids.npy", np.arange(5000, dtype=np.int32))
    text = forebay.index.tokens(str(tmp_path / "text"), str(tmp_path / "ids.npy"))
    p = forebay.Pipeline(
        forebay.Plan(text.dataset, global_batch_size=8, seed=0, units=forebay.TokenWindows(64)),
        forebay.Tokens(),
    )
    return p.to_numpy(tuning=tuning)


def test_a_token_lane_reports_its_allocations_and_takes_the_lookahead(tmp_path):
    rep = _token_pipe(tmp_path).resources()
    assert {u.what for u in rep.uses if u.engine == "tokens"} == {
        "read arena",
        "staging regions",
        "output batches",
    }
    batch = 8 * 65 * 8  # ([batch, seq + 1] int64 ids)
    assert (
        _use(rep, "staging regions").bytes == (4 + 2) * batch
    )  # (the default look-ahead, plus two uploading)
    for depth in (2, 8):
        pipe = _token_pipe(tmp_path, forebay.Tuning(loader=forebay.tuning.Loader(lookahead=depth)))
        args, kw = pipe._token_args()
        assert forebay._forebay.TokenPlanner(*args, **kw).lookahead == depth  # (the native setting)
        assert _use(pipe.resources(), "staging regions").bytes == (depth + 2) * batch
    it = iter(_token_pipe(tmp_path, forebay.Tuning(loader=forebay.tuning.Loader(lookahead=2))))
    next(it)  # (the lane opens with that look-ahead)
    it.close()


def test_each_image_column_reports_its_own_arena_and_staging(ds, tmp_path):
    paths = sorted(str(p) for p in Path(ds).parent.glob("*.jpg"))
    forebay.index.table(
        str(tmp_path / "two"),
        {"image": paths, "second": paths, "label": [0] * len(paths)},
        file_columns={"image": forebay.index.File(), "second": forebay.index.File()},
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "two")), global_batch_size=8, seed=0)
    one = (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.Resize((12, 12)))
        .to_numpy()
        .resources()
    )
    two = (
        forebay.Pipeline(plan, forebay.Image(), forebay.Image("second"))
        .transform(forebay.Resize((12, 12)), columns=("image", "second"))
        .to_numpy()
        .resources()
    )
    assert [u.engine for u in one.uses if u.what == "read arena"] == ["image"]
    assert sorted(u.engine for u in two.uses if u.what == "read arena") == [
        "image image",
        "image second",
    ]
    assert sorted(u.engine for u in two.uses if u.what == "staging regions") == [
        "image image",
        "image second",
    ]
