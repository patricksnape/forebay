"""Versioned manifests: each write publishes a new version, one penstock file (`_forebay/vNNNNNNNN.penstock`); a
writer claims its number first (`vNNNNNNNN.claim`, create-only), so racing writers take different numbers and no
number is used twice; readers see the newest published version."""

import os
import zipfile

import numpy as np
import pytest

import forebay
from forebay import _table
from forebay.tools import _manifest as M


def _index(tmp_path, labels):
    paths = []
    for i in range(len(labels)):
        p = tmp_path / f"{i}.bin"
        p.write_bytes(bytes([i]) * 3)
        paths.append(str(p))
    out = str(tmp_path / "ds")
    os.makedirs(out, exist_ok=True)
    forebay.index.table(
        out, {"blob": paths, "label": labels}, file_columns={"blob": forebay.index.File()}
    )
    return forebay.Dataset(out)


def test_reindex_publishes_a_new_version_file(tmp_path):
    ds = _index(tmp_path, [0, 1, 2, 3])
    man = ds.dataset_dir + "/_forebay"
    assert M.versions(man) == [1]
    assert os.path.normpath(ds.manifest_path()) == os.path.normpath(f"{man}/v00000001.penstock")
    assert {"rows.arrow", "objects.arrow", "meta.arrow", "columns.arrow"} <= set(
        zipfile.ZipFile(ds.manifest_path()).namelist()
    )
    ds = _index(tmp_path, [5, 5, 6, 6])
    assert M.versions(man) == [1, 2] and ds.manifest_path().endswith("v00000002.penstock")
    assert ds.sql("SELECT COUNT(DISTINCT label) AS n FROM labels") == [{"n": 2}]
    assert sorted(os.listdir(man)) == [
        "v00000001.claim",
        "v00000001.penstock",
        "v00000002.claim",
        "v00000002.penstock",
    ]


def test_a_claimed_number_is_never_reused(tmp_path):
    ds = _index(tmp_path, [0, 1])
    man = ds.dataset_dir + "/_forebay"
    first = open(ds.manifest_path(), "rb").read()
    # Another writer has claimed 2 and is still uploading: its version is invisible, and the next writer takes 3.
    _table.put(f"{man}/v00000002.claim", b"", create=True)
    assert ds.manifest_path().endswith("v00000001.penstock")
    out = M.write_manifest(ds.dataset_dir, {}, {"label": np.asarray([7, 8])}, [], "test")
    assert out.endswith("v00000003.penstock") and M.versions(man) == [1, 3]
    assert (
        open(f"{man}/v00000001.penstock", "rb").read() == first
    )  # (a published version never changes)
    # A withdrawn version keeps its claim: the number stays used.
    M.withdraw(out)
    assert M.versions(man) == [1]
    assert M.write_manifest(ds.dataset_dir, {}, {"label": np.asarray([9, 9])}, [], "test").endswith(
        "v00000004.penstock"
    )


def test_create_only_put_refuses_a_second_writer(tmp_path):
    p = str(tmp_path / "v00000001.claim")
    _table.put(p, b"a", create=True)
    with pytest.raises(FileExistsError):
        _table.put(p, b"b", create=True)
    assert _table.get(p) == b"a"


def test_amend_publishes_the_next_version_and_rebases(tmp_path, monkeypatch):
    ds = _index(tmp_path, [0, 1, 2])
    man = ds.dataset_dir + "/_forebay"
    v1 = open(ds.manifest_path(), "rb").read()
    out = M.amend(man, {"extra.arrow": _table.encode({"x": np.arange(3)})})
    assert out.endswith("v00000002.penstock")
    assert open(f"{man}/v00000001.penstock", "rb").read() == v1
    assert list(_table.read(f"{out}/extra.arrow")["x"]) == [0, 1, 2]
    assert M.read_meta(man)["rows"] == 3
    # Another writer publishes between this amendment's read and its claim: the amendment moves onto that version.
    real, calls = M.versions, []

    def racing(dest, endpoint=None):
        calls.append(1)
        if (
            len(calls) == 2
        ):  # (after the amendment read version 2: another writer publishes version 3)
            M.amend(man, {"other.arrow": _table.encode({"y": np.arange(3)})})
        return real(dest, endpoint)

    monkeypatch.setattr(M, "versions", racing)
    out = M.amend(man, {"mine.arrow": _table.encode({"z": np.arange(3)})})
    monkeypatch.setattr(M, "versions", real)
    names = set(zipfile.ZipFile(out).namelist())
    assert {"extra.arrow", "other.arrow", "mine.arrow"} <= names, names


def test_a_staged_version_is_invisible_until_published(tmp_path):
    ds = _index(tmp_path, [0, 1])
    man = ds.dataset_dir + "/_forebay"
    staged = M.stage_manifest(ds.dataset_dir, {}, {"label": np.asarray([3, 4, 5])}, [], "test")
    assert M.read_meta(man)["rows"] == 2 and os.path.exists(staged.path)
    with M.pinned(man, staged.dir):  # (Python readers can check it first)
        assert M.read_meta(man)["rows"] == 3
        M.amend(
            man, {"labels-like.arrow": _table.encode({"a": np.arange(3)})}
        )  # (rewritten in place: staged)
    assert M.versions(man) == [1]
    out = M.publish(staged)
    assert M.read_meta(man)["rows"] == 3 and "labels-like.arrow" in zipfile.ZipFile(out).namelist()
    assert not os.path.exists(staged.path)


def test_no_manifest_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no forebay manifest"):
        M.manifest_path(str(tmp_path / "_forebay"))


def test_a_manifest_published_elsewhere_reads_the_files_where_they_are(tmp_path):
    # (its objects lie outside its own root: read as named, not rebased onto it as a moved dataset's would be)
    (tmp_path / "files").mkdir()
    for i in range(4):
        (tmp_path / "files" / f"{i}.txt").write_bytes(bytes([65 + i]) * (5 + i))
    r = forebay.index.files(
        str(tmp_path / "elsewhere"),
        str(tmp_path / "files" / "*.txt"),
        files_dir=str(tmp_path / "files"),
    )
    assert (
        r.dataset.dataset_dir == str(tmp_path / "elsewhere")
        and not (tmp_path / "files" / "_forebay").exists()
    )
    col = r.columns[0]
    pipe = forebay.Pipeline(
        forebay.Plan(r.dataset, global_batch_size=4, shuffle=forebay.Shuffle.NONE),
        forebay.Bytes(col),
    )
    _, batch = next(iter(pipe.epoch(0)))
    assert list(batch[col]) == [bytes([65 + i]) * (5 + i) for i in range(4)]


def test_a_manifest_of_another_format_version_is_refused_naming_the_fix(tmp_path):
    """Format version 3 names a blob's locations `<column>_object`, `_offset`, `_len`; an older manifest is indexed
    again, not read with the wrong names."""
    pa = pytest.importorskip("pyarrow")
    import io

    import pyarrow.ipc as ipc

    from forebay import _forebay

    (tmp_path / "files").mkdir()
    for i in range(3):
        (tmp_path / "files" / f"{i}.txt").write_bytes(b"x" * (i + 1))
    ix = forebay.index.files(
        str(tmp_path / "files"), str(tmp_path / "files" / "*.txt"), column="text"
    )
    path = ix.manifest_path
    raw = open(path, "rb").read()
    members = [
        (n, raw[o : o + ln])
        for n, o, ln, _ in _forebay.penstock_index(path, None)
        if n != "penstock"
    ]
    rows = ipc.open_file(pa.BufferReader(dict(members)["rows.arrow"])).schema.names
    assert "text_len" in rows and not any("." in c for c in rows)
    meta = ipc.open_file(pa.BufferReader(dict(members)["meta.arrow"])).read_all()
    i = meta.schema.get_field_index("format_version")
    meta = meta.set_column(i, meta.schema.field(i), pa.array([2], meta.schema.field(i).type))
    out = io.BytesIO()
    with ipc.new_file(out, meta.schema) as w:
        w.write_table(meta)
    members = [(n, out.getvalue() if n == "meta.arrow" else d) for n, d in members]
    with open(path, "wb") as f:
        f.write(_forebay.penstock_encode(members))
    with pytest.raises(ValueError, match="manifest format version 2.*index the dataset again"):
        len(forebay.Dataset(str(tmp_path / "files")))
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "files")), global_batch_size=3)
    with pytest.raises(Exception, match="manifest format version 2"):
        next(iter(forebay.Pipeline(plan, forebay.Bytes("text")).to_numpy().epoch(0)))
