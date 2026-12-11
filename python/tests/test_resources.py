"""Pipeline.resources(): the allocations each lane reports are the ones it makes, knobs move them, and the notes
follow the totals."""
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
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (40, 48, 3), np.uint8)).save(p, quality=90)
        paths.append(str(p))
    forebay.index.table(str(d / "ds"), {"image": paths, "label": [i % 3 for i in range(48)]},
                        files={"image": forebay.index.File()})
    return str(d / "ds")


@pytest.fixture(scope="module")
def tds(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("res_t") / "ds")
    forebay.writer.write(d, {"t": forebay.writer.Blob(), "label": np.int64},
                         [{"t": [np.full(64, i, np.float32).tobytes() for i in range(48)], "label": np.arange(48)}])
    return d


def _image(ds, tuning=None):
    p = forebay.Pipeline(forebay.Plan(forebay.Dataset(ds), global_batch_size=8, seed=0)).image().transform(
        forebay.RandomResizedCrop(32))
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
    assert rep.host_total() == sum(u.bytes for u in rep.uses if u.place in (Place.HOST, Place.PINNED))
    assert "page cache" in rep.text()


def test_knobs_move_the_allocations(ds, tds):
    rep = _image(ds).resources()
    lean = _image(ds, forebay.Tuning(io=forebay.tuning.IO(read_arena_mb=8),
                                     image=forebay.tuning.Image(staging_buffers=2))).resources()
    assert _use(lean, "read arena").bytes == 8 << 20
    assert _use(lean, "staging regions").bytes < _use(rep, "staging regions").bytes
    tensor = forebay.Pipeline(forebay.Plan(forebay.Dataset(tds), global_batch_size=8, seed=0)).tensor(
        "t", forebay.DType.FLOAT32, (64,)).tuned(forebay.Tuning(io=forebay.tuning.IO(read_arena_mb=16)))
    assert _use(tensor.to_numpy().resources(), "read arena").bytes == 16 << 20


def test_a_short_place_gets_a_note(ds, monkeypatch):
    import forebay.resources as res

    monkeypatch.setattr(res, "available_ram_bytes", lambda: 1 << 20)
    rep = _image(ds).resources()
    assert any(n.startswith("host memory is short") for n in rep.notes), rep.notes
    assert rep.as_dict()["available"]["host"] == 1 << 20
