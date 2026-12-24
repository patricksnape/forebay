"""Priming as shard / run / commit: the same dataset as prime, resume, refusals, blobs shared across
shards."""

import os

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import priming


def _ds(tmp_path, n=96, repeat=False):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n // 2 if repeat else n):
        p = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (20, 24, 3), np.uint8)).save(p)
        paths.append(str(p))
    # Every image twice, far apart: rows in different shards share a blob.
    if repeat:
        paths = paths + paths
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"),
        {"image": paths, "label": [i % 3 for i in range(n)]},
        file_columns={"image": forebay.index.File()},
    )
    return forebay.Dataset(str(tmp_path / "ds"))


def _pixels(ds, steps=4):
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE), forebay.Image()
    ).transform(forebay.Resize(18), forebay.CenterCrop(16))
    it = pipe.to_numpy().steps()
    try:
        return np.concatenate([b["image"] for _, (_s, b) in zip(range(steps), it)])
    finally:
        # An abandoned iterator keeps its loader threads blocked.
        it.close()


def test_shard_run_commit_matches_prime(tmp_path):
    ds = _ds(tmp_path)
    kw = {
        "transcode": {"image": forebay.writer.Image(forebay.Codec.JPEG, short_side=16)},
        "file_mb": 0,
        "group_rows": 8,
    }
    forebay.prime(ds, str(tmp_path / "a"), **kw)
    shards = priming.shard(ds, str(tmp_path / "b"), **kw)
    assert len(shards) == 12 and [s.first_row for s in shards[:2]] == [0, 8]
    for s in shards[:5]:
        assert priming.run(s) > 0
    assert len(priming.pending(str(tmp_path / "b"))) == 7
    with pytest.raises(RuntimeError, match="7 of 12 shards have not run"):
        priming.commit(str(tmp_path / "b"))
    for s in priming.pending(str(tmp_path / "b")):
        priming.run(s)
    # Done: skipped.
    assert priming.run(shards[0]) == 0
    b = priming.commit(str(tmp_path / "b"))
    assert np.array_equal(_pixels(forebay.Dataset(str(tmp_path / "a"))), _pixels(b))
    # Running prime again resumes: every shard is already written.
    rep = forebay.prime(ds, str(tmp_path / "a"), **kw)
    assert "resumed: 12 of 12 shards were already primed" in rep.notes
    # A shard of an older prime of the same output is refused.
    priming.shard(ds, str(tmp_path / "b"), **{**kw, "group_rows": 16})
    with pytest.raises(ValueError, match="another prime"):
        priming.run(shards[0])


def test_blob_shared_across_shards_is_written_once(tmp_path):
    ds = _ds(tmp_path, repeat=True)
    rep = forebay.prime(ds, str(tmp_path / "p"), file_mb=0, group_rows=8)
    assert rep.unique_blobs == 48 and rep.blob_refs == 96
    p = forebay.Dataset(str(tmp_path / "p"))
    assert np.array_equal(_pixels(ds, 12), _pixels(p, 12))
    files = sorted(os.listdir(tmp_path / "p" / "data"))
    assert len(files) == 12
    # The second half's rows point into the first half's files: their own hold only null slots.
    sizes = [os.path.getsize(tmp_path / "p" / "data" / f) for f in files]
    assert max(sizes[6:]) < min(sizes[:6]) / 4


def test_two_passes_stage_then_write_the_same_dataset(tmp_path):
    ds = _ds(tmp_path, repeat=True)
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0),
        forebay.Image(),
        # A random order: blobs out of order.
    ).transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    kw = {
        "order": pipe,
        "transcode": {"image": forebay.writer.Image(forebay.Codec.JPEG, short_side=16)},
        "file_mb": 0,
        "group_rows": 8,
    }
    forebay.prime(ds, str(tmp_path / "one"), passes=1, **kw)
    out = str(tmp_path / "two")
    first = priming.shard(ds, out, passes=2, **kw)
    assert first and all(s.stage for s in first)
    later = [s for s in priming._shard_list(priming._shards.load(out))][0]
    with pytest.raises(RuntimeError, match="staging tasks"):
        priming.run(later)
    waves = 0
    while todo := priming.pending(out):
        for s in todo:
            priming.run(s)
        waves += 1
    assert waves == 2
    p = priming.commit(out)
    assert np.array_equal(_pixels(forebay.Dataset(str(tmp_path / "one")), 12), _pixels(p, 12))
    assert not [f for f in os.listdir(f"{out}/_forebay/prime/stage")]
    # One call does both passes too.
    rep = forebay.prime(ds, str(tmp_path / "three"), passes=2, **kw)
    assert np.array_equal(_pixels(p, 12), _pixels(forebay.Dataset(rep.dataset_dir), 12))


def test_a_worker_checks_its_own_shard_without_listing(tmp_path, monkeypatch):
    from forebay import _table

    ds = _ds(tmp_path, n=32)
    kw = {
        "transcode": {"image": forebay.writer.Image(forebay.Codec.JPEG, short_side=16)},
        "file_mb": 0,
        "group_rows": 8,
    }
    shards = priming.shard(ds, str(tmp_path / "b"), **kw)
    assert priming.run(shards[0]) > 0
    listings = []
    real = _table.listing
    monkeypatch.setattr(_table, "listing", lambda *a, **k: listings.append(a) or real(*a, **k))
    # A retry of a finished shard: two lookups, no listing.
    assert priming.run(shards[0]) == 0
    assert listings == []
    os.remove(
        shards[0].dataset_dir
        + "/data/"
        + priming._shards.load(shards[0].dataset_dir).data_path(0).rsplit("/", 1)[-1]
    )
    # Its media file is gone: the retry writes it again.
    assert priming.run(shards[0]) > 0


@pytest.mark.parametrize("passes", [1, 2])
def test_a_worker_reads_only_its_slice_of_the_plan(tmp_path, monkeypatch, passes):
    from forebay import _table

    # Blobs shared across shards.
    ds = _ds(tmp_path, n=32, repeat=True)
    kw = {
        "transcode": {"image": forebay.writer.Image(forebay.Codec.JPEG, short_side=16)},
        "file_mb": 0,
        "group_rows": 8,
        "passes": passes,
    }
    forebay.prime(ds, str(tmp_path / "a"), **kw)
    priming.shard(ds, str(tmp_path / "b"), **kw)
    read = []
    real = _table.read
    monkeypatch.setattr(_table, "read", lambda uri, *a, **k: read.append(uri) or real(uri, *a, **k))
    priming._shards._CACHE.clear()
    while todo := priming.pending(str(tmp_path / "b")):
        for s in todo:
            read.clear()
            # A shard of reused blobs writes none: they were written at their first use.
            priming.run(s)
            whole = [
                u
                for u in read
                if u.rsplit("/", 1)[-1] in ("rows.arrow", "blobs.arrow", "objects.arrow")
            ]
            # The task's own rows, blobs and objects only.
            assert whole == [], whole
    b = priming.commit(str(tmp_path / "b"))
    assert np.array_equal(_pixels(forebay.Dataset(str(tmp_path / "a"))), _pixels(b))
