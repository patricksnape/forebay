"""forebay.index.lance: a Lance dataset's media located by byte range (pylance), legacy binary and
blob v2."""

import os

import numpy as np
import pytest

lance = pytest.importorskip("lance")
pa = pytest.importorskip("pyarrow")

import forebay  # noqa: E402
from forebay import _table  # noqa: E402
from forebay import _manifest as M  # noqa: E402
from forebay.index._lance import blob_path  # noqa: E402


def _values(uri):
    man = forebay.Dataset(uri).manifest_path()
    rows = _table.read(f"{man}/rows.arrow")
    objs = _table.tolist(_table.read(f"{man}/objects.arrow")["path"])
    out = []
    for i in range(len(rows["image_len"])):
        o, off, ln = (int(rows[f"image_{k}"][i]) for k in ("object", "offset", "len"))
        # A local object's path lacks its leading "/" (on Windows it is already absolute).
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
    r = forebay.index.lance(uri, uri)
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
    r = forebay.index.lance(uri, uri)
    assert r.columns[0] == "image" and r.rows == 7 and r.manifest_path.endswith(".penstock")
    assert _values(uri) == vals


def test_new_format_plain_binary_is_refused(tmp_path):
    t = pa.table({"image": pa.array([b"x" * 10] * 4, pa.binary())})
    uri = str(tmp_path / "v2.lance")
    lance.write_dataset(t, uri, data_storage_version="2.2")
    with pytest.raises(ValueError, match="encoded in pages"):
        forebay.index.lance(uri, uri)


def test_blob_path_matches_lance():
    # lance-core blob_path: the 32-bit id, bit-reversed, as 32 binary digits.
    assert blob_path("d", "k", 1).endswith("/k/10000000000000000000000000000000.blob")


def test_a_nullable_integer_column_stays_exact(tmp_path):
    ids = [2**53, 2**53 + 1, None] * 3
    sch = pa.schema([lance.blob_field("image"), pa.field("id_", pa.int64())])
    t = pa.table([lance.blob_array([b"x"] * 9), pa.array(ids, pa.int64())], schema=sch)
    uri = str(tmp_path / "ids.lance")
    # Nulls in every fragment.
    lance.write_dataset(t, uri, data_storage_version="2.2", max_rows_per_file=4)
    forebay.index.lance(uri, uri)
    stored = forebay.attributes(forebay.Dataset(uri)).stored["id_"]
    assert stored.dtype == np.int64 and stored.tolist() == ids


def test_a_nullable_bool_column_keeps_its_nulls(tmp_path):
    flags = [True, None, False] * 3
    sch = pa.schema([lance.blob_field("image"), pa.field("flag", pa.bool_())])
    t = pa.table([lance.blob_array([b"x"] * 9), pa.array(flags, pa.bool_())], schema=sch)
    uri = str(tmp_path / "flags.lance")
    lance.write_dataset(t, uri, data_storage_version="2.2", max_rows_per_file=4)
    forebay.index.lance(uri, uri)
    assert forebay.attributes(forebay.Dataset(uri)).stored["flag"].tolist() == flags


def test_a_manifest_written_elsewhere_reads_the_dataset_in_place(tmp_path):
    # The manifest's objects are the Lance files in place, not rebased onto the manifest's root.
    vals = _payloads(4)
    sch = pa.schema([lance.blob_field("image"), pa.field("label", pa.int64())])
    uri = str(tmp_path / "data.lance")
    lance.write_dataset(
        pa.table([lance.blob_array(vals), pa.array(range(4))], schema=sch),
        uri,
        data_storage_version="2.2",
    )
    r = forebay.index.lance(str(tmp_path / "manifests"), uri)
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


@pytest.mark.parametrize("version", ["legacy", "2.1", "2.2"])
def test_nulls_in_a_blob_column_are_empty_values(tmp_path, version):
    values = [b"abc", None, b"", b"defg"]
    uri = str(tmp_path / "l.lance")
    if version == "2.2":
        column, field = lance.blob_array(values), lance.blob_field("image")
    else:
        # The older kind of blob column, which a legacy file stores as plain bytes.
        column = pa.array(values, pa.large_binary())
        field = pa.field("image", pa.large_binary(), metadata={"lance-encoding:blob": "true"})
    table = pa.Table.from_arrays([column], schema=pa.schema([field]))
    lance.write_dataset(table, uri, data_storage_version=version)
    if version == "2.1":
        with pytest.raises(ValueError, match="image is a blob column of an older kind"):
            forebay.index.lance(uri, uri)
        return
    forebay.index.lance(uri, uri)
    assert _values(uri) == [b"abc", b"", b"", b"defg"]
