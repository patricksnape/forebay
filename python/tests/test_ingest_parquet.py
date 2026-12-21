"""forebay.tools.ingest_parquet: HF-style parquet (image struct {bytes, path} + caption) -> Lance
with a blob column; bytes verbatim, other columns kept, captions readable by forebay.text."""

import os

import pytest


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
        pq.write_table(
            pa.table(
                {
                    "image": pa.array(
                        [
                            {"bytes": b, "path": f"{i}.jpg"}
                            for i, b in enumerate(blobs[3 * k : 3 * k + 3], 3 * k)
                        ],
                        img_t,
                    ),
                    "caption": [f"caption {i}" for i in range(3 * k, 3 * k + 3)],
                    "label": [i % 2 for i in range(3 * k, 3 * k + 3)],
                }
            ),
            tmp_path / f"train-{k}.parquet",
        )
    out = str(tmp_path / "out")
    ingest(out, str(tmp_path / "train-*.parquet"), ["image"])
    rows, objs, meta = _read_manifest(out)
    assert meta["rows"] == 6 and set(meta["scalar_columns"]) >= {"id", "caption", "label"}
    # The bytes where the manifest says they are.
    assert meta["blob_columns"] == ["image"]
    objs = _objects_at(objs, meta["dataset_uri"], out)
    got = [
        _table.get_range(
            os.path.join(os.sep, objs[int(rows["image_object"][i])]),
            int(rows["image_offset"][i]),
            int(rows["image_len"][i]),
        )
        for i in range(6)
    ]
    assert got == blobs
    assert _table.tolist(rows["label"]) == [i % 2 for i in range(6)]
    assert column_strings(fb.Dataset(out), "caption") == [f"caption {i}" for i in range(6)]
