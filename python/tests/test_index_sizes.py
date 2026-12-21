"""index.files / index.table record local images' width and height from their headers, so batches
report crops."""

import io
import os
import pathlib

import numpy as np
import pytest
from PIL import Image

import forebay


def _write(path, w, h, fmt):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    b = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(b, fmt)
    with open(path, "wb") as f:
        f.write(b.getvalue())


def test_index_files_records_image_sizes(tmp_path):
    sizes = {"a/0.jpg": (40, 30), "a/1.png": (25, 50), "b/2.jpg": (64, 48), "b/3.jpeg": (33, 17)}
    for rel, (w, h) in sizes.items():
        _write(str(tmp_path / "img" / rel), w, h, "PNG" if rel.endswith(".png") else "JPEG")
    forebay.index.files(
        str(tmp_path / "ds"),
        str(tmp_path / "img" / "**" / "*.*"),
        fields_from_path=forebay.index.PARENT,
    )
    ds = forebay.Dataset(str(tmp_path / "ds"))
    attrs = forebay.attributes(ds)
    # Any OS.
    keys = [
        pathlib.Path(os.path.relpath(k, tmp_path / "img")).as_posix() for k in forebay.row_keys(ds)
    ]
    assert [(int(w), int(h)) for w, h in zip(attrs["width"], attrs["height"])] == [
        sizes[k] for k in keys
    ]
    # The crop box each sample drew, inside its source image, and the flip.
    _, b = next(
        iter(
            forebay.Pipeline(forebay.Plan(ds, global_batch_size=4, seed=0), forebay.Image())
            .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
            .to_numpy()
        )
    )
    crop = np.asarray(b["crop"])
    assert not np.isnan(crop).any() and "flip" in b
    for r, (x, y, w, h) in zip(b["row"], crop):
        sw, sh = sizes[keys[r]]
        assert 0 <= x and 0 <= y and x + w <= sw + 1e-3 and y + h <= sh + 1e-3


def test_unknown_size_leaves_no_partial_columns(tmp_path):
    # One image whose size the header parser does not read (GIF): no width / height columns at all.
    _write(str(tmp_path / "img" / "a" / "0.jpg"), 20, 10, "JPEG")
    _write(str(tmp_path / "img" / "a" / "1.gif"), 20, 10, "GIF")
    rows = {"image": [str(tmp_path / "img" / "a" / "0.jpg"), str(tmp_path / "img" / "a" / "1.gif")]}
    forebay.index.table(str(tmp_path / "ds"), rows, file_columns={"image": forebay.index.File()})
    attrs = forebay.attributes(forebay.Dataset(str(tmp_path / "ds")))
    assert "width" not in attrs and "height" not in attrs


def test_given_sizes_are_kept(tmp_path):
    # Rows that carry width and height keep them: the headers are not read.
    _write(str(tmp_path / "img" / "0.jpg"), 20, 10, "JPEG")
    rows = {"image": [str(tmp_path / "img" / "0.jpg")], "width": [999], "height": [7]}
    forebay.index.table(str(tmp_path / "ds"), rows, file_columns={"image": forebay.index.File()})
    attrs = forebay.attributes(forebay.Dataset(str(tmp_path / "ds")))
    assert int(attrs["width"][0]) == 999 and int(attrs["height"][0]) == 7


def test_unreadable_header_warns_and_names_the_file(tmp_path):
    _write(str(tmp_path / "img" / "a" / "0.jpg"), 20, 10, "JPEG")
    (tmp_path / "img" / "a" / "1.jpg").write_bytes(b"not a jpeg")
    with pytest.warns(
        UserWarning, match=r"1 of 2 images have no readable header \(.*1\.jpg\)"
    ) as rec:
        forebay.index.files(
            str(tmp_path / "ds"),
            str(tmp_path / "img" / "**" / "*.jpg"),
            fields_from_path=forebay.index.PARENT,
        )
    # Points at the caller, not forebay's internals.
    assert rec[0].filename == __file__
    attrs = forebay.attributes(forebay.Dataset(str(tmp_path / "ds")))
    assert "width" not in attrs


def test_dataset_len_rows_and_classes(tmp_path):
    for rel in ("dog/0.jpg", "cat/0.jpg", "cat/1.jpg"):
        _write(str(tmp_path / "img" / rel), 8, 6, "JPEG")
    forebay.index.files(
        str(tmp_path / "ds"),
        str(tmp_path / "img" / "**" / "*.jpg"),
        fields_from_path=forebay.index.PARENT,
    )
    ds = forebay.Dataset(str(tmp_path / "ds"))
    assert len(ds) == 3 and ds.classes == ["cat", "dog"]
    keys = forebay.row_keys(ds)
    for r in range(3):
        rec = ds[r]
        assert rec["source"] == keys[r] and ds.classes[rec["label"]] == rec["class"]
        assert isinstance(rec["label"], int) and (rec["width"], rec["height"]) == (8, 6)
    assert ds[-1] == ds[2]
    with pytest.raises(IndexError):
        ds[3]
    # One row, decoded, as the record's docstring shows.
    _, b = next(
        iter(
            forebay.Pipeline(
                forebay.Plan(ds, global_batch_size=1, rows=[2], last=forebay.Last.PARTIAL),
                forebay.Image(),
            ).to_numpy()
        )
    )
    assert b["image"].shape[-2:] == (6, 8) and list(b["row"]) == [2]


def test_first_failed_sample_warns_once(tmp_path):
    import warnings

    for i in range(6):
        _write(str(tmp_path / "img" / f"{i}.jpg"), 8, 6, "JPEG")
    (tmp_path / "img" / "6.jpg").write_bytes(b"\xff\xd8" + b"\0" * 64 + b"\xff\xd9")
    rows = {
        "image": [str(tmp_path / "img" / f"{i}.jpg") for i in range(7)],
        "width": [8] * 7,
        "height": [6] * 7,
    }
    forebay.index.table(str(tmp_path / "ds"), rows, file_columns={"image": forebay.index.File()})
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")), global_batch_size=7, shuffle=forebay.Shuffle.NONE
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((6, 8)))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        loop = iter(pipe.to_numpy())
        failed = sum(int(next(loop)[1]["failures"]) for _ in range(3))
        loop.close()
    ours = [w for w in rec if "failed to read or decode" in str(w.message)]
    assert failed == 3 and len(ours) == 1 and ours[0].filename == __file__
    with pytest.raises(RuntimeError, match="exceeds max_failures=0"):
        next(iter(pipe.to_numpy(max_failures=0)))


def test_list_arguments_as_torchvision_takes_them(tmp_path):
    for i in range(4):
        _write(str(tmp_path / "img" / f"{i}.jpg"), 40, 30, "JPEG")
    forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "img" / "*.jpg"))
    ds = forebay.Dataset(str(tmp_path / "ds"))
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=4), forebay.Image()).transform(
        forebay.RandomResizedCrop([16, 16], scale=[0.5, 1.0]),
        forebay.Normalize([0.5, 0.5, 0.5], [0.2, 0.2, 0.2]),
    )
    _, b = next(iter(pipe.to_numpy()))
    assert b["image"].shape == (4, 3, 16, 16)
    # Iterating a dataset reads its manifest once and yields every row's record.
    assert [r["source"] for r in ds] == forebay.row_keys(ds)
    with pytest.raises(TypeError, match="index it with forebay.index.files"):
        len(forebay.Dataset(str(tmp_path / "img"), kind=forebay.SourceKind.FOLDER))


def test_a_user_column_named_failures_is_not_a_count(tmp_path):
    for i in range(4):
        _write(str(tmp_path / "img" / f"{i}.jpg"), 8, 6, "JPEG")
    forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "img" / "*.jpg"))
    pipe = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=4),
        forebay.Python(lambda s: {"failures": np.zeros(3)}),
    )
    _, b = next(iter(pipe))
    assert b["failures"].shape == (4, 3)
