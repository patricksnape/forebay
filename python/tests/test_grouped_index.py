"""Grouped manifests (primed and written datasets): locations as a per-group index plus per-row parts."""

import os
import zipfile

import numpy as np

import forebay
from forebay import _table, writer
from forebay.tools import _manifest as M


def test_grouped_index_round_trips_with_shared_values(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "PART_ROWS", 8)  # (several parts)
    rng = np.random.default_rng(0)
    n, g = 37, 4
    obj = np.repeat(np.arange(n // 10 + 1), 10)[:n]
    off = np.cumsum(rng.integers(1, 1000, n)) + 5
    ln = rng.integers(0, 900, n)
    # A value shared with an earlier group (another object, an earlier offset) and an empty value.
    obj[30], off[30], ln[30] = obj[2], off[2], ln[2]
    ln[11] = 0
    blobs = {
        "img": (obj.tolist(), off.tolist(), ln.tolist()),
        "aux": (obj.tolist(), (off * 2).tolist(), ln.tolist()),
    }
    ix = M.grouped_index(blobs, n, g)
    assert len(ix.parts) == 5 and len(ix.groups["first_row"]) == 10
    assert any(sh is not None for _, _, sh in ix.parts)
    os.makedirs(tmp_path / "ds")
    d = M.write_manifest(
        str(tmp_path / "ds"),
        blobs,
        {"label": np.arange(n)},
        ["a", "b", "c", "d"],
        "test",
        group_rows=g,
    )
    rows = M.read_rows(d)
    for c, (o, f, ll) in blobs.items():
        assert np.array_equal(rows[f"{c}_object"], o) and np.array_equal(rows[f"{c}_offset"], f)
        assert np.array_equal(rows[f"{c}_len"], ll)
    assert np.array_equal(rows["label"], np.arange(n))


def test_written_dataset_is_grouped_and_reads_back(tmp_path):
    vals = [bytes([i % 256]) * (i * 13 + 1) for i in range(150)]
    out = str(tmp_path / "ds")
    with writer.Writer(out, {"blob": writer.Blob(), "label": np.int64}, group_rows=16) as w:
        w.write({"blob": vals, "label": list(range(150))})
    man = forebay.Dataset(out).manifest_path()
    assert {"groups.arrow", "index/part-00000.arrow"} <= set(zipfile.ZipFile(man).namelist())
    assert "blob_offset" not in _table.read(
        f"{man}/rows.arrow"
    )  # (no per-row locations in rows.arrow)
    rows = M.read_rows(man)
    objs = _table.tolist(_table.read(f"{man}/objects.arrow")["path"])

    # (a local object's path is absolute without its leading "/": "home/..." on Unix, already "C:/..." on Windows)
    def local(p):
        return p if os.path.isabs(p) else "/" + p

    got = [
        _table.get_range(
            local(objs[int(rows["blob_object"][i])]),
            int(rows["blob_offset"][i]),
            int(rows["blob_len"][i]),
        )
        for i in range(150)
    ]
    assert got == vals
    # The engine reads it too (Rust: groups.arrow at open, the part on first use).
    pipe = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(out), global_batch_size=10, seed=0, shuffle=forebay.Shuffle.NONE
        ),
        forebay.Python(
            lambda s: {"n": np.frombuffer(s["blob"], np.uint8)[:1].copy()}, columns=["blob"]
        ),
    )
    it = iter(pipe.to_numpy())
    _, b = next(it)
    it.close()
    assert [int(x) for x in np.asarray(b["n"]).ravel()] == [i % 256 for i in range(10)]


def test_blob_bytes_counts_every_row(tmp_path, monkeypatch):
    """The stored bytes, summed in Rust over the manifest in place: a grouped manifest (a value shared by two rows
    counts for both, as the rows read it) and a table of files agree with the rows' lengths."""
    monkeypatch.setattr(M, "PART_ROWS", 8)
    rng = np.random.default_rng(1)
    n = 37
    obj = np.repeat(np.arange(4), 10)[:n]
    off = np.cumsum(rng.integers(1, 1000, n)) + 5
    ln = rng.integers(0, 900, n)
    obj[30], off[30], ln[30] = obj[2], off[2], ln[2]
    blobs = {"img": (obj.tolist(), off.tolist(), ln.tolist())}
    os.makedirs(tmp_path / "g")
    M.write_manifest(
        str(tmp_path / "g"),
        blobs,
        {"label": np.arange(n)},
        ["a", "b", "c", "d"],
        "test",
        group_rows=4,
    )
    assert M.blob_bytes(str(tmp_path / "g" / "_forebay")) == int(ln.sum())
    paths = []
    for i in range(5):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(b"x" * (100 * i + 3))
        paths.append(str(p))
    forebay.index.table(
        str(tmp_path / "t"),
        {"x": paths, "label": list(range(5))},
        file_columns={"x": forebay.index.File()},
    )
    assert M.blob_bytes(str(tmp_path / "t" / "_forebay")) == sum(100 * i + 3 for i in range(5))
