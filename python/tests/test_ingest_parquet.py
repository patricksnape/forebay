"""forebay.tools.ingest_parquet: HF-style parquet (image struct {bytes, path} + caption) -> Lance
with a blob column; bytes verbatim, other columns kept, captions readable by forebay.text."""
import os

import pytest

import forebay.lance as fl

pa = pytest.importorskip("pyarrow")


def test_hf_parquet_roundtrip(tmp_path):
    import pyarrow.parquet as pq

    import forebay as fb
    from forebay import _table
    from forebay.tools.union import _objects_at, _read_manifest
    from forebay.text import column_strings
    from forebay.tools.ingest_parquet import ingest

    img_t = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    blobs = [bytes([i]) * (10 + i) for i in range(6)]
    for k in range(2):
        pq.write_table(pa.table({"image": pa.array([{"bytes": b, "path": f"{i}.jpg"} for i, b in
                                                   enumerate(blobs[3 * k:3 * k + 3], 3 * k)], img_t),
                                 "caption": [f"caption {i}" for i in range(3 * k, 3 * k + 3)],
                                 "label": [i % 2 for i in range(3 * k, 3 * k + 3)]}),
                       tmp_path / f"train-{k}.parquet")
    out = str(tmp_path / "out")
    ingest(out, str(tmp_path / "train-*.parquet"), ["image"])
    info = fl.info(out)
    assert info.rows == 6 and set(info.names) >= {"id", "image", "caption", "label"}
    rows, objs, meta = _read_manifest(out)                  # the bytes where the manifest says they are
    objs = _objects_at(objs, meta["dataset_uri"], out)
    got = [_table.get_range(os.path.join(os.sep, objs[int(rows["image.object"][i])]), int(rows["image.offset"][i]),
                            int(rows["image.len"][i])) for i in range(6)]
    assert got == blobs
    assert list(fl.read(out, ["label"])["label"]) == [i % 2 for i in range(6)]
    assert column_strings(fb.Dataset(out), "caption") == [f"caption {i}" for i in range(6)]
