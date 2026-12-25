"""index.files / index.table record local images' width and height from their headers, so batches
report crops."""

import io
import os
import pathlib
import warnings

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
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=4, seed=0), forebay.Image())
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
        .to_numpy()
        .steps()
    )
    crop = np.asarray(b["crop"])
    assert not np.isnan(crop).any() and "flip" in b
    for r, (x, y, w, h) in zip(b["row"], crop):
        sw, sh = sizes[keys[r]]
        assert 0 <= x and 0 <= y and x + w <= sw + 1e-3 and y + h <= sh + 1e-3


def test_a_file_that_is_no_image_leaves_the_others_their_sizes(tmp_path):
    a = tmp_path / "img" / "a"
    _write(str(a / "0.jpg"), 20, 10, "JPEG")
    _write(str(a / "1.gif"), 20, 10, "GIF")
    (a / "0.txt").write_text("notes")
    paths = [str(a / f) for f in ("0.txt", "0.jpg", "1.gif")]
    with pytest.warns(UserWarning, match=r"2 of 3 files.*not images: 1 \.txt; .*read: 1 GIF") as w:
        ix = forebay.index.files(str(tmp_path / "ds"), paths)
    assert len(w) == 1
    attrs = forebay.attributes(ix.dataset)
    assert attrs["width"].tolist() == [0, 20, 0] and attrs["height"].tolist() == [0, 10, 0]
    plan = forebay.Plan(ix.dataset, global_batch_size=1, where="width > 0")
    _, b = next(forebay.Pipeline(plan, forebay.Image()).to_numpy().steps())
    assert b["image"].shape == (1, 3, 10, 20)


def test_images_of_formats_not_read_warn_when_there_are_no_others(tmp_path):
    for f in ("BMP", "GIF"):
        _write(str(tmp_path / f"0.{f.lower()}"), 20, 10, f)
    rows = {"image": [str(tmp_path / "0.bmp"), str(tmp_path / "0.gif")]}
    with pytest.warns(UserWarning, match=r"2 of 2 files.*does not read: 1 BMP, 1 GIF"):
        forebay.index.table(
            str(tmp_path / "ds"), rows, file_columns={"image": forebay.index.File()}
        )


def test_files_that_are_not_images_are_indexed_without_a_warning(tmp_path):
    for i in range(2):
        (tmp_path / f"{i}.bin").write_bytes(bytes(9))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ix = forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "*.bin"), column="x")
    assert "width" not in ix.columns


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
        UserWarning, match=r"1 of 2 files have no readable image header \(.*1\.jpg\)"
    ) as rec:
        forebay.index.files(
            str(tmp_path / "ds"),
            str(tmp_path / "img" / "**" / "*.jpg"),
            fields_from_path=forebay.index.PARENT,
        )
    # Points at the caller, not forebay's internals.
    assert rec[0].filename == __file__
    attrs = forebay.attributes(forebay.Dataset(str(tmp_path / "ds")))
    assert np.asarray(attrs["width"]).tolist() == [20, 0]
    assert np.asarray(attrs["height"]).tolist() == [10, 0]


@pytest.fixture
def messy(tmp_path):
    """Twelve images, of which row 3 is missing and row 7 is damaged."""
    paths = [str(tmp_path / "img" / f"{i}.jpg") for i in range(12)]
    for i, p in enumerate(paths):
        _write(p, 40 + i, 30, "JPEG")
    os.remove(paths[3])
    with open(paths[7], "wb") as f:
        f.write(b"not a jpeg")
    with pytest.warns(UserWarning) as rec:
        ix = forebay.index.table(
            str(tmp_path / "ds"),
            {"image": paths, "label": ["cat", "dog", "fox"] * 4},
            file_columns={"image": forebay.index.File()},
        )
    said = [str(w.message) for w in rec]
    assert any("1 of 12 files do not exist" in m and "3.jpg" in m for m in said), said
    assert any("1 of 12 files have no readable image header" in m and "7.jpg" in m for m in said), (
        said
    )
    return ix.dataset


def _batches(plan, *ops, **kw):
    pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(*ops)
    return [b for _, b in pipe.to_numpy(**kw).epoch(0)]


def test_a_missing_and_a_damaged_file_cost_their_own_rows_only(messy):
    """Rows keep their numbers, the others keep their sizes, and `where` leaves the two out."""
    assert len(messy) == 12
    width = np.asarray(forebay.attributes(messy)["width"]).tolist()
    assert width == [0 if i in (3, 7) else 40 + i for i in range(12)]

    good = forebay.Plan(messy, global_batch_size=5, seed=0, where="width > 0")
    got = _batches(good, forebay.RandomResizedCrop(16), max_failures=0)
    rows = np.concatenate([b["row"] for b in got])
    assert sorted(rows.tolist()) == [i for i in range(12) if i not in (3, 7)]
    assert all(np.isfinite(b["crop"]).all() for b in got)
    pipe = forebay.Pipeline(good, forebay.Image()).transform(forebay.RandomResizedCrop(16))
    titles = {i.title for i in pipe.check()}
    assert "files that could not be read" not in titles


@pytest.mark.parametrize(
    "ops",
    [
        (forebay.RandomResizedCrop(16),),
        (forebay.ResizeShortestEdge([16], max_size=32), forebay.Pad(multiple_of=32)),
    ],
    ids=["rrc", "se"],
)
def test_rows_without_a_file_fail_and_name_the_reason(messy, ops):
    plan = forebay.Plan(messy, global_batch_size=12, seed=0)
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(*ops).to_numpy()
    with pytest.warns(RuntimeWarning, match="2 sample"):
        ((_, batch),) = list(pipe.epoch(0))
    assert batch["failures"] == 2
    assert not {3, 7} & set(batch["row"].tolist())
    assert max(batch["image"].shape[-2:]) <= 32
    reasons = {f.row: f.reason for f in pipe.failed_samples()}
    assert set(reasons) == {3, 7}
    issues = {i.title: i for i in pipe.check()}
    assert "2 of 12 rows" in issues["files that could not be read"].detail


def test_a_damaged_file_does_not_hide_that_all_images_are_one_size(tmp_path):
    for i in range(4):
        _write(str(tmp_path / "img" / f"{i}.jpg"), 32, 24, "JPEG")
    (tmp_path / "img" / "2.jpg").write_bytes(b"")
    with pytest.warns(UserWarning, match="1 of 4 files have no readable image header"):
        ds = forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "img" / "*.jpg")).dataset
    plan = forebay.Plan(ds, global_batch_size=3, seed=0, where="width > 0")
    pipe = forebay.Pipeline(plan, forebay.Image()).to_numpy(max_failures=0)
    assert next(iter(pipe.epoch(0)))[1]["image"].shape == (3, 3, 24, 32)


def test_no_file_at_all_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="none of the 2 files exists"):
        forebay.index.files(str(tmp_path / "ds"), [str(tmp_path / f"{i}.jpg") for i in range(2)])


def test_a_missing_npy_file_keeps_its_row(tmp_path):
    paths = [str(tmp_path / f"{i}.npy") for i in range(3)]
    for p in paths[:2]:
        np.save(p, np.ones((2, 4), np.float32))
    with pytest.warns(UserWarning, match="1 of 3 files do not exist"):
        ds = forebay.index.table(
            str(tmp_path / "ds"), {"x": paths}, file_columns={"x": forebay.index.File()}
        ).dataset
    assert len(ds) == 3
    plan = forebay.Plan(ds, global_batch_size=2, seed=0, rows=[0, 1])
    pipe = forebay.Pipeline(plan, forebay.Tensor("x", pad=2)).to_numpy(max_failures=0)
    assert next(iter(pipe.epoch(0)))[1]["x"].shape == (2, 2, 4)


def test_classes_of_a_table(messy, tmp_path):
    assert messy.classes == ["cat", "dog", "fox"]
    fixed = forebay.index.table(
        str(tmp_path / "val"), {"label": ["fox", "cat"]}, classes={"label": messy.classes}
    ).dataset
    assert fixed.classes == ["cat", "dog", "fox"]
    assert np.asarray(forebay.attributes(fixed)["label"]).tolist() == [2, 0]
    numbers = forebay.index.table(
        str(tmp_path / "n"), {"label": [0, 1] * 8, "kind": ["a", "b"] * 8}
    )
    with pytest.raises(ValueError, match=r"numbers without names.*those of \['kind'\]"):
        _ = numbers.dataset.classes
    with pytest.raises(ValueError, match="no label column"):
        _ = forebay.index.table(str(tmp_path / "s"), {"score": [0.5, 1.0]}).dataset.classes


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
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=1, rows=[2], last=forebay.Last.PARTIAL),
            forebay.Image(),
        )
        .to_numpy()
        .steps()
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
        loop = pipe.to_numpy().steps()
        failed = sum(int(next(loop)[1]["failures"]) for _ in range(3))
        loop.close()
    ours = [w for w in rec if "failed to read or decode" in str(w.message)]
    assert failed == 3 and len(ours) == 1 and ours[0].filename == __file__
    with pytest.raises(RuntimeError, match="exceeds max_failures=0"):
        next(pipe.to_numpy(max_failures=0).steps())


def test_list_arguments_as_torchvision_takes_them(tmp_path):
    for i in range(4):
        _write(str(tmp_path / "img" / f"{i}.jpg"), 40, 30, "JPEG")
    forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "img" / "*.jpg"))
    ds = forebay.Dataset(str(tmp_path / "ds"))
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=4), forebay.Image()).transform(
        forebay.RandomResizedCrop([16, 16], scale=[0.5, 1.0]),
        forebay.Normalize([0.5, 0.5, 0.5], [0.2, 0.2, 0.2]),
    )
    _, b = next(pipe.to_numpy().steps())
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
    _, b = next(pipe.steps())
    assert b["failures"].shape == (4, 3)


def test_file_columns_must_be_a_dict(tmp_path):
    with pytest.raises(TypeError, match="is not a dict of the columns that hold files"):
        forebay.index.table(str(tmp_path / "ds"), {"image": ["a.jpg"]}, file_columns=["image"])
