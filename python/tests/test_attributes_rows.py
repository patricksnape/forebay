import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402
from forebay.tools.index_files import File, index_table  # noqa: E402


def test_rows_without_attribute_columns(tmp_path):
    # Only file columns (and the source column, never an attribute): Sintel-style pairs.
    rows = []
    for i in range(12):
        for k in ("a", "b"):
            (tmp_path / f"{k}{i}.bin").write_bytes(bytes([i]) * 4)
        rows.append({"img1": str(tmp_path / f"a{i}.bin"), "img2": str(tmp_path / f"b{i}.bin")})
    index_table(str(tmp_path), rows, files={"img1": File(), "img2": File()})
    a = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), batch=4)).attributes()
    assert a.values == {} and a.rows == 12
