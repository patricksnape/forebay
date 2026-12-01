"""Versioned manifests: each write commits a new version (root written last, only if absent); readers see the
newest committed one; a racing commit takes the next number."""
import os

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
    forebay.index.table(out, {"blob": paths, "label": labels}, files={"blob": forebay.index.File()})
    return forebay.Dataset(out)


def test_reindex_commits_a_new_version(tmp_path):
    ds = _index(tmp_path, [0, 1, 2, 3])
    assert M.versions(ds.uri + "/_forebay") == [1]
    assert os.path.basename(ds.manifest_dir()).startswith("v00000001-")
    ds = _index(tmp_path, [5, 5, 6, 6])
    assert M.versions(ds.uri + "/_forebay") == [1, 2]
    assert os.path.basename(ds.manifest_dir()).startswith("v00000002-")
    assert ds.sql("SELECT COUNT(DISTINCT label) AS n FROM labels") == [{"n": 2}]
    # An uncommitted version (files, no root) is invisible.
    os.makedirs(ds.uri + "/_forebay/v00000003-0badc0de")
    assert os.path.basename(ds.manifest_dir()).startswith("v00000002-")
    assert M.read_meta(ds.uri + "/_forebay")["rows"] == 4


def test_create_only_put_refuses_a_second_writer(tmp_path):
    p = str(tmp_path / "root.arrow")
    _table.put(p, b"a", create=True)
    with pytest.raises(FileExistsError):
        _table.put(p, b"b", create=True)
    assert _table.get(p) == b"a"


def test_a_racing_commit_takes_the_next_version(tmp_path, monkeypatch):
    ds = _index(tmp_path, [0, 1])
    real = M.versions
    calls = []

    def stale(dest, endpoint=None):  # (the first look misses a commit that lands meanwhile)
        calls.append(1)
        return [] if len(calls) == 1 else real(dest, endpoint)

    committed = ds.manifest_dir()
    before = {f: open(os.path.join(committed, f), "rb").read() for f in os.listdir(committed)}
    monkeypatch.setattr(M, "versions", stale)
    out = M.write_manifest(ds.uri, {}, {"label": np.asarray([7, 8])}, [], "test")
    assert real(ds.uri + "/_forebay") == [1, 2]
    # Version 2's root names the directory the losing commit staged (its name keeps the number it first tried).
    root = forebay._table.read(ds.uri + "/_forebay/v00000002.arrow")
    assert forebay._table.tolist(root["dir"]) == [os.path.basename(out)]
    assert os.path.basename(ds.manifest_dir()) == os.path.basename(out)
    # The loser of the race for version 1 wrote only into its own directory: version 1 is untouched.
    assert {f: open(os.path.join(committed, f), "rb").read() for f in os.listdir(committed)} == before
