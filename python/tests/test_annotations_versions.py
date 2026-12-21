"""Annotation sets and kind corrections live in the manifest's penstock: committing one publishes a
new version, a new version of the dataset carries them over, and older set versions stay in the
versions that held them."""

import os
import zipfile

import numpy as np
import pytest

import forebay
from forebay import _table


def _index(tmp_path, names):
    """A dataset of one tiny file per name (the row key is its path), indexed in place, in this
    order."""
    paths = []
    for n in names:
        p = tmp_path / f"{n}.bin"
        p.write_bytes(n.encode())
        paths.append(str(p))
    out = str(tmp_path / "ds")
    os.makedirs(out, exist_ok=True)
    forebay.index.table(
        out, {"blob": paths, "source": paths}, file_columns={"blob": forebay.index.File()}
    )
    return forebay.Dataset(out), paths


def _annotate(ds, paths, name, values):
    ann = forebay.annotations.annotate(ds, name)
    ann.from_table(
        {"path": paths, "q": values}, on="path", columns={"q": forebay.annotations.Numeric()}
    )
    return ann.commit()


def test_a_set_is_stored_in_row_order_without_its_keys(tmp_path):
    ds, paths = _index(tmp_path, ["a", "b", "c"])
    out = _annotate(ds, paths, "meta", [1.0, 2.0, 3.0])
    assert out.endswith("v00000002.penstock/annotations/meta/v1")
    assert "source" not in _table.read(
        f"{out}/rows.arrow"
    )  # (the version's own rows hold the keys)
    assert "annotations/meta/v1/meta.arrow" in zipfile.ZipFile(ds.manifest_path()).namelist()
    assert list(forebay.attributes(ds)["q"]) == [1.0, 2.0, 3.0]


def test_a_reindex_carries_sets_and_kinds(tmp_path):
    ds, paths = _index(tmp_path, ["a", "b", "c"])
    _annotate(ds, paths, "meta", [1.0, 2.0, 3.0])
    forebay.kinds.set_kinds(ds, {"blob": forebay.kinds.Kind(forebay.Codec.RAW)})
    # The same rows again: the set is carried as it is (row order, no keys).
    ds, _ = _index(tmp_path, ["a", "b", "c"])
    assert "source" not in _table.read(f"{ds.manifest_path()}/annotations/meta/v1/rows.arrow")
    assert list(forebay.attributes(ds)["q"]) == [1.0, 2.0, 3.0]
    assert forebay.kinds.kinds(ds)["blob"].codec is forebay.Codec.RAW
    # Reordered rows: the set keeps its keys and re-joins by them.
    ds, _ = _index(tmp_path, ["c", "a", "b"])
    assert "source" in _table.read(f"{ds.manifest_path()}/annotations/meta/v1/rows.arrow")
    assert list(forebay.attributes(ds)["q"]) == [3.0, 1.0, 2.0]
    assert forebay.kinds.kinds(ds)["blob"].codec is forebay.Codec.RAW
    # A row the set never saw: loading says so.
    ds, _ = _index(tmp_path, ["c", "a", "b", "d"])
    with pytest.raises(ValueError, match="have no annotation"):
        forebay.attributes(ds)


def test_older_set_versions_stay_in_older_manifest_versions(tmp_path):
    ds, paths = _index(tmp_path, ["a", "b"])
    _annotate(ds, paths, "meta", [1.0, 2.0])
    _annotate(ds, paths, "meta", [5.0, 6.0])
    names = zipfile.ZipFile(ds.manifest_path()).namelist()
    assert any(n.startswith("annotations/meta/v2/") for n in names)
    assert not any(
        n.startswith("annotations/meta/v1/") for n in names
    )  # (one version per set per penstock)
    assert forebay.annotations.list_annotations(ds) == {"meta": [1, 2]}
    assert list(forebay.attributes(ds)["q"]) == [5.0, 6.0]
    assert list(forebay.attributes(ds, sets={"meta": 1})["q"]) == [1.0, 2.0]
    with pytest.raises(ValueError, match="no version 7"):
        forebay.attributes(ds, sets={"meta": 7})
    np.testing.assert_array_equal(forebay.attributes(ds)["q"], [5.0, 6.0])


def test_a_prime_carries_the_sources_sets_in_its_own_row_order(tmp_path):
    from PIL import Image

    from forebay.annotations import row_keys

    paths = []
    for i in range(6):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(p)
        paths.append(str(p))
    src = str(tmp_path / "src")
    os.makedirs(src)
    forebay.index.table(
        src, {"image": paths, "source": paths}, file_columns={"image": forebay.index.File()}
    )
    ds = forebay.Dataset(src)
    _annotate(ds, paths, "meta", [float(i) for i in range(6)])
    forebay.kinds.set_kinds(ds, {"image": forebay.kinds.Kind(forebay.Codec.PNG)})
    out = str(tmp_path / "primed")
    forebay.prime(ds, out, order=[4, 1, 5, 0, 3, 2])
    primed = forebay.Dataset(out)
    keys = row_keys(primed)[1]
    assert keys == [paths[i] for i in (4, 1, 5, 0, 3, 2)]
    assert list(forebay.attributes(primed)["q"]) == [4.0, 1.0, 5.0, 0.0, 3.0, 2.0]
    assert forebay.kinds.kinds(primed)["image"].codec is forebay.Codec.PNG
