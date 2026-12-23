"""forebay.index.Template: fields read from paths, the ready-made layouts, labels and their codes,
and errors that name the paths that do not match."""

import os

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay.index._template import common_dir, glob_root


def _tree(root, rels):
    for r in rels:
        p = os.path.join(root, r)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(p)


def _rows(ds):
    d = forebay.Dataset(str(ds))
    return [d[i] for i in range(len(d))]


def test_fields_and_types():
    t = forebay.index.Template("{cam}/{run:d}_{t:f}/{name}.{_}")
    cols, categories = t.columns(["/d/left/3_0.5/a.jpg", "/d/right/12_1e3/b.png"], "/d/")
    assert cols == {
        "cam": ["left", "right"],
        "run": [3, 12],
        "t": [0.5, 1000.0],
        "name": ["a", "b"],
    }
    assert categories == {"cam": None, "name": None}
    deep, _ = forebay.index.Template("{group:**}/{file}").columns(["/r/a/b/c/x.jpg"], "/r/")
    assert deep == {"group": ["a/b/c"], "file": ["x.jpg"]}


def test_image_folder_and_parent_differ_on_nested_classes(tmp_path):
    # The review's layout: classes hold a session directory.
    _tree(tmp_path / "img", ["ant/session1/frame.jpg", "zebra/session1/frame.jpg"])
    glob = str(tmp_path / "img" / "**" / "*.jpg")
    forebay.index.files(str(tmp_path / "a"), glob, fields_from_path=forebay.index.IMAGE_FOLDER)
    forebay.index.files(str(tmp_path / "b"), glob, fields_from_path=forebay.index.PARENT)
    assert [(r["class"], r["label"]) for r in _rows(tmp_path / "a")] == [("ant", 0), ("zebra", 1)]
    assert [r["class"] for r in _rows(tmp_path / "b")] == ["session1", "session1"]
    # (a glob over one class folder: PARENT still names it, matching whole paths)
    forebay.index.files(
        str(tmp_path / "c"),
        str(tmp_path / "img" / "ant" / "session1" / "*.jpg"),
        fields_from_path=forebay.index.PARENT,
    )
    assert _rows(tmp_path / "c")[0]["class"] == "session1"


def test_a_list_of_paths_is_relative_to_its_common_directory_and_classes_fix_the_codes(tmp_path):
    _tree(tmp_path / "img", ["b/1.jpg", "c/2.jpg"])
    paths = [
        (tmp_path / "img" / "b" / "1.jpg").as_posix(),
        (tmp_path / "img" / "c" / "2.jpg").as_posix(),
    ]
    t = forebay.index.Template("{class}/{_}", label="class", classes=["a", "b", "c"])
    forebay.index.files(str(tmp_path / "ds"), paths, fields_from_path=t)
    assert [r["label"] for r in _rows(tmp_path / "ds")] == [1, 2]
    with pytest.raises(ValueError, match=r"classes \['c'\] are not in classes="):
        forebay.index.Template("{class}/{_}", label="class", classes=["b"]).columns(
            paths, (tmp_path / "img").as_posix() + "/"
        )


def test_a_path_that_does_not_match_is_an_error_that_names_it():
    with pytest.raises(
        ValueError, match=r"1 of 2 paths .* do not match, for example \['x/y/z.jpg'\]"
    ):
        forebay.index.Template("{class}/{_}").columns(["/r/a/b.jpg", "/r/x/y/z.jpg"], "/r/")
    with pytest.raises(ValueError, match="not one of its fields"):
        forebay.index.Template("{class}/{_}", label="kind")
    with pytest.raises(ValueError, match="named twice"):
        forebay.index.Template("{a}/{a}")
    with pytest.raises(ValueError, match="label columns"):
        forebay.index.Template("{label}/{class}", label="class")


def test_default_roots():
    assert glob_root("data/images/**/*.jpg") == "data/images/"
    assert glob_root("s3://b/ds/train/*/*.jpg") == "s3://b/ds/train/"
    assert common_dir(["/a/b/c/1.jpg", "/a/b/d/2.jpg"]) == "/a/b/"


def test_table_file_columns_and_shard_keys_take_templates(tmp_path):
    import io
    import tarfile

    _tree(tmp_path / "img", ["cam0/a.jpg", "cam1/b.jpg"])
    forebay.index.table(
        str(tmp_path / "t"),
        {
            "image": [
                str(tmp_path / "img" / "cam0" / "a.jpg"),
                str(tmp_path / "img" / "cam1" / "b.jpg"),
            ],
            "y": [1, 2],
        },
        file_columns={
            "image": forebay.index.File(fields_from_path=forebay.index.Template("{cam}/{_}"))
        },
    )
    assert [(r["cam"], r["y"]) for r in _rows(tmp_path / "t")] == [("cam0", 1), ("cam1", 2)]
    with tarfile.open(tmp_path / "s.tar", "w") as tf:
        for k in ("train/7", "val/9"):
            b = io.BytesIO()
            Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(b, "JPEG")
            ti = tarfile.TarInfo(f"{k}.jpg")
            ti.size = len(b.getvalue())
            tf.addfile(ti, io.BytesIO(b.getvalue()))
    out = forebay.index.shards(
        str(tmp_path), str(tmp_path), key=forebay.index.Template("{split}/{id:d}")
    ).manifest_path
    rows = _rows(os.path.dirname(os.path.dirname(out)))
    assert [(r["split"], r["id"]) for r in rows] == [("train", 7), ("val", 9)]


def test_relative_to_dir_matches_whole_directories(tmp_path):
    """relative_to_dir is a directory: its sibling with a longer name is outside it, and a relative
    one is resolved."""
    for d in ("root/ant", "root/zebra", "root2/zebra"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "a.jpg").write_bytes(b"")
    t = forebay.index.Template("{class}/{_}", label="class", relative_to_dir=str(tmp_path / "root"))
    inside = [(tmp_path / "root" / c / "a.jpg").as_posix() for c in ("ant", "zebra")]
    assert t.columns(inside, "")[0]["class"] == ["ant", "zebra"]
    with pytest.raises(ValueError, match="are not in"):
        t.columns(inside + [(tmp_path / "root2" / "zebra" / "a.jpg").as_posix()], "")
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        rel = forebay.index.Template("{class}/{_}", label="class", relative_to_dir="root")
        assert rel.columns(inside, "")[0]["class"] == ["ant", "zebra"]
    finally:
        os.chdir(cwd)


def test_an_index_result_feeds_a_plan(tmp_path):
    """Every indexer returns an `Indexed`: its dataset samples the indexed rows; its manifest path
    is the version."""
    for c in ("ant", "zebra"):
        (tmp_path / "img" / c).mkdir(parents=True)
        (tmp_path / "img" / c / "a.jpg").write_bytes(b"\xff\xd8\xff")
    res = forebay.index.files(
        str(tmp_path / "ds"),
        str(tmp_path / "img" / "**" / "*.jpg"),
        fields_from_path=forebay.index.IMAGE_FOLDER,
    )
    assert isinstance(res, forebay.index.Indexed) and res.rows == 2 and len(res.dataset) == 2
    assert res.manifest_path.endswith(".penstock") and os.path.exists(res.manifest_path)
    assert res.columns[0] == "image" and "label" in res.columns
    plan = forebay.Plan(res.dataset, global_batch_size=2)
    assert len(plan.dataset) == 2


@pytest.mark.parametrize("per", [1, 2, 3])
def test_a_template_field_is_a_category_however_many_files_share_a_value(tmp_path, per):
    """A template's string field is a category of the rows, even when half or all of its values are
    distinct."""
    for corpus in ("code", "web"):
        (tmp_path / "tok" / corpus).mkdir(parents=True)
        for k in range(per):
            np.save(tmp_path / "tok" / corpus / f"{k}.npy", np.arange(100, dtype=np.uint32))
    ix = forebay.index.tokens(
        str(tmp_path / "tok"),
        str(tmp_path / "tok" / "**/*.npy"),
        fields_from_path=forebay.index.Template("{corpus}/**"),
    )
    a = forebay.attributes(ix.dataset)
    assert a.names["corpus"] == ["code", "web"]
    assert a["corpus"].tolist() == [0] * per + [1] * per
    _tree(tmp_path / "img", [f"{c}/{k}.jpg" for c in ("ant", "bee") for k in range(per)])
    files = forebay.index.files(
        str(tmp_path / "ds"),
        str(tmp_path / "img" / "**" / "*.jpg"),
        fields_from_path=forebay.index.Template("{kind}/{_}"),
    )
    a = forebay.attributes(files.dataset)
    assert a.names["kind"] == ["ant", "bee"] and a["kind"].tolist() == [0] * per + [1] * per
    table = forebay.index.table(
        str(tmp_path / "t"),
        {"image": sorted(str(p) for p in (tmp_path / "img").rglob("*.jpg"))},
        file_columns={
            "image": forebay.index.File(fields_from_path=forebay.index.Template("{kind}/{_}"))
        },
    )
    assert forebay.attributes(table.dataset).names["kind"] == ["ant", "bee"]
