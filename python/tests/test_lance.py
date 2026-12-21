"""forebay.lance.index: a Lance dataset's media located by byte range (pylance), legacy binary and blob v2."""

import os

import numpy as np
import pytest

lance = pytest.importorskip("lance")
pa = pytest.importorskip("pyarrow")

import forebay  # noqa: E402
import forebay.lance  # noqa: E402
from forebay import _table  # noqa: E402
from forebay.tools import _manifest as M  # noqa: E402


def _values(uri):
    man = forebay.Dataset(uri).manifest_path()
    rows = _table.read(f"{man}/rows.arrow")
    objs = _table.tolist(_table.read(f"{man}/objects.arrow")["path"])
    out = []
    for i in range(len(rows["image_len"])):
        o, off, ln = (int(rows[f"image_{k}"][i]) for k in ("object", "offset", "len"))
        # (a local object's path is absolute without its leading "/"; on Windows it is already absolute)
        with M.open_ranged(objs[o] if os.path.isabs(objs[o]) else "/" + objs[o]) as f:
            f.seek(off)
            out.append(f.read(ln))
    return out


def _payloads(n):
    rng = np.random.default_rng(0)
    # Small, medium and large values: a blob column stores them inline, packed and dedicated.
    sizes = [rng.integers(1, 64), 70_000, 9 << 20] * (n // 3) + [5] * (n % 3)
    return [rng.bytes(int(s)) for s in sizes]


def test_legacy_plain_binary_columns_in_place(tmp_path):
    vals = [bytes([i % 256]) * (i * 37 + 1) for i in range(300)]
    t = pa.table(
        {
            "image": pa.array(vals, pa.binary()),
            "label": pa.array([f"c{i % 4}" for i in range(300)]),
            "score": pa.array(np.linspace(0, 1, 300)),
        }
    )
    uri = str(tmp_path / "legacy.lance")
    lance.write_dataset(
        t, uri, data_storage_version="legacy", max_rows_per_group=64, max_rows_per_file=200
    )
    r = forebay.lance.index(uri)
    assert r.columns == ("image", "label", "score") and r.rows == 300 and len(r.dataset) == 300
    assert _values(uri) == vals
    ds = forebay.Dataset(uri)
    assert ds.sql("SELECT label, COUNT(*) AS n FROM labels GROUP BY label ORDER BY label")[0] == {
        "label": "c0",
        "n": 75,
    }


def test_blob_v2_columns_inline_packed_and_dedicated(tmp_path):
    vals = _payloads(7)
    sch = pa.schema([lance.blob_field("image"), pa.field("label", pa.int64())])
    t = pa.table([lance.blob_array(vals), pa.array(range(7))], schema=sch)
    uri = str(tmp_path / "blob.lance")
    lance.write_dataset(t, uri, data_storage_version="2.2")
    r = forebay.lance.index(uri)
    assert r.columns[0] == "image" and r.rows == 7 and r.manifest_path.endswith(".penstock")
    assert _values(uri) == vals


def test_new_format_plain_binary_is_refused(tmp_path):
    t = pa.table({"image": pa.array([b"x" * 10] * 4, pa.binary())})
    uri = str(tmp_path / "v2.lance")
    lance.write_dataset(t, uri, data_storage_version="2.2")
    with pytest.raises(ValueError, match="encoded in pages"):
        forebay.lance.index(uri)


def test_blob_path_matches_lance():
    # lance-core blob_path: the 32-bit id, bit-reversed, as 32 binary digits.
    assert forebay.lance.blob_path("d", "k", 1).endswith("/k/10000000000000000000000000000000.blob")


def test_a_nullable_integer_column_stays_exact(tmp_path):
    ids = [2**53, 2**53 + 1, None] * 3
    sch = pa.schema([lance.blob_field("image"), pa.field("id_", pa.int64())])
    t = pa.table([lance.blob_array([b"x"] * 9), pa.array(ids, pa.int64())], schema=sch)
    uri = str(tmp_path / "ids.lance")
    lance.write_dataset(
        t, uri, data_storage_version="2.2", max_rows_per_file=4
    )  # (nulls in every fragment)
    forebay.lance.index(uri)
    stored = forebay.attributes(forebay.Dataset(uri)).stored["id_"]
    assert stored.dtype == np.int64 and stored.tolist() == ids


def test_a_nullable_bool_column_keeps_its_nulls(tmp_path):
    flags = [True, None, False] * 3
    sch = pa.schema([lance.blob_field("image"), pa.field("flag", pa.bool_())])
    t = pa.table([lance.blob_array([b"x"] * 9), pa.array(flags, pa.bool_())], schema=sch)
    uri = str(tmp_path / "flags.lance")
    lance.write_dataset(t, uri, data_storage_version="2.2", max_rows_per_file=4)
    forebay.lance.index(uri)
    assert forebay.attributes(forebay.Dataset(uri)).stored["flag"].tolist() == flags


def test_a_manifest_written_elsewhere_reads_the_dataset_in_place(tmp_path):
    # (the manifest's objects are the Lance dataset's files where they are, not rebased onto the manifest's root)
    vals = _payloads(4)
    sch = pa.schema([lance.blob_field("image"), pa.field("label", pa.int64())])
    uri = str(tmp_path / "data.lance")
    lance.write_dataset(
        pa.table([lance.blob_array(vals), pa.array(range(4))], schema=sch),
        uri,
        data_storage_version="2.2",
    )
    r = forebay.lance.index(uri, manifest_dir=str(tmp_path / "manifests"))
    assert r.dataset.dataset_dir == str(tmp_path / "manifests") and not os.path.exists(
        f"{uri}/_forebay"
    )
    pipe = forebay.Pipeline(
        forebay.Plan(r.dataset, global_batch_size=4, shuffle=forebay.Shuffle.NONE),
        forebay.Bytes("image"),
        forebay.Fields("label"),
    )
    _, batch = next(iter(pipe.epoch(0)))
    assert list(batch["image"]) == vals and batch["label"].tolist() == [0, 1, 2, 3]
