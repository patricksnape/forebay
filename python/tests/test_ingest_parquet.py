"""forebay.tools.ingest_parquet: HF-style parquet (image struct {bytes, path} + caption) -> Lance
with a blob column; bytes verbatim, other columns kept, captions readable by forebay.text."""
import shutil

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("lance")
if shutil.which("forebay-manifest") is None:
    pytest.skip("needs forebay-manifest on PATH", allow_module_level=True)


def test_hf_parquet_roundtrip(tmp_path):
    import lance
    import pyarrow.parquet as pq

    import forebay as fb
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
    ds = lance.dataset(out)
    assert ds.count_rows() == 6 and set(ds.schema.names) >= {"id", "image", "caption", "label"}
    got = [ds.take_blobs("image", indices=[i])[0].read() for i in range(6)]
    assert got == blobs
    assert column_strings(fb.Dataset(out), "caption") == [f"caption {i}" for i in range(6)]
