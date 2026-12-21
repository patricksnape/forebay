import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402


def test_rows_without_attribute_columns(tmp_path):
    # Only file columns (and the source column, never an attribute): Sintel-style pairs.
    rows = []
    for i in range(12):
        for k in ("a", "b"):
            (tmp_path / f"{k}{i}.bin").write_bytes(bytes([i]) * 4)
        rows.append({"img1": str(tmp_path / f"a{i}.bin"), "img2": str(tmp_path / f"b{i}.bin")})
    fb.index.table(
        str(tmp_path), rows, file_columns={"img1": fb.index.File(), "img2": fb.index.File()}
    )
    a = fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=4).attributes()
    assert a.values == {} and a.rows == 12
