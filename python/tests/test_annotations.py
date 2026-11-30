import pytest




def test_category_codes_follow_sorted_values_not_row_order():
    """A dataset and its primed dataset (rows in another order) must code a class the same way."""
    from forebay.annotations import _codes

    a, names_a = _codes(["cat", "dog", None, "airplane", "cat"])
    b, names_b = _codes(["airplane", "dog", "cat", float("nan"), "cat"])
    assert names_a == names_b == ["airplane", "cat", "dog"]
    assert a.tolist() == [1, 2, -1, 0, 1] and b.tolist() == [0, 2, 1, -1, 1]
    # Numbers sort numerically before text.
    assert _codes([10, 2, "x", 2])[1] == [2, 10, "x"]


def test_lane_label_codes_a_string_column(tmp_path):
    """The image lane's own batch["label"] codes a string label column by sorted value, as .fields does."""
    import os

    import numpy as np
    from PIL import Image

    import forebay

    # Class names in rows deliberately out of sorted order, so first-appearance coding would differ.
    names = ["dog", "cat", "dog", "bird", "cat", "dog", "bird", "cat"] * 2
    paths = []
    for i in range(len(names)):
        p = tmp_path / f"{i:02d}.jpg"
        Image.fromarray(np.full((40, 48, 3), 16 * i, np.uint8)).save(p, quality=90)
        paths.append(str(p))
    out = str(tmp_path / "ds")
    os.makedirs(out)
    forebay.index.table(out, {"image": paths, "label": names}, files={"image": forebay.index.File()})

    plan = forebay.Plan(forebay.Dataset(out), batch=8, seed=0, shuffle=forebay.Shuffle.NONE)
    lane = forebay.Pipeline(plan).image(size=32, crop=forebay.Crop.NONE).to_numpy()
    fields = forebay.Pipeline(plan).image(size=32, crop=forebay.Crop.NONE).fields("label").to_numpy()
    expected = {"bird": 0, "cat": 1, "dog": 2}
    for (_, a), (_, b) in zip(lane, fields):
        want = [expected[names[r]] for r in a["row"]]
        assert np.asarray(a["label"]).tolist() == want
        assert np.asarray(b["label"]).tolist() == want
        if a["position"][-1] + 1 >= len(names):
            break
    assert forebay.Pipeline(plan).image().attributes().names["label"] == ["bird", "cat", "dog"]


def test_upgrade_manifest_converts_json_metadata(tmp_path):
    """A format-1 manifest (meta.json, kinds.json) converts to format 2 (Arrow) and reads back the same."""
    import json
    import os

    import numpy as np
    from PIL import Image

    import forebay
    from forebay import _table
    from forebay.tools import _manifest as M
    from forebay.tools.upgrade_manifest import upgrade

    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(p)
        paths.append(str(p))
    out = str(tmp_path / "ds")
    os.makedirs(out)
    forebay.index.table(out, {"image": paths, "label": ["b", "a", "b", "c"]}, files={"image": forebay.index.File()})
    forebay.set_kinds(out, {"image": forebay.Kind(forebay.Codec.PNG, forebay.Role.MASK)})
    man = out + "/_forebay"
    want, kinds_want = M.read_meta(man), forebay.kinds(out)
    # Turn it back into a format-1 manifest: its tables in _forebay/ itself (no versions), JSON metadata.
    import shutil

    vdir = M.manifest_dir(man)
    for f in os.listdir(vdir):
        shutil.move(os.path.join(vdir, f), os.path.join(man, f))
    os.rmdir(vdir)
    for v in M.versions(man):
        os.unlink(f"{man}/v{v:08d}.arrow")
    old = dict(want, format_version=1)
    (tmp_path / "ds/_forebay/meta.json").write_text(json.dumps(old))
    (tmp_path / "ds/_forebay/kinds.json").write_text(json.dumps({"image": kinds_want["image"].as_dict()}))
    for f in (M.META_FILE, M.COLUMNS_FILE, M.KINDS_FILE):
        os.unlink(f"{man}/{f}")
    with pytest.raises(ValueError, match="older forebay"):
        M.read_meta(man)
    assert len(upgrade(out)) == 2
    got = M.read_meta(man)
    assert {k: got[k] for k in want if k != "format_version"} == {k: want[k] for k in want if k != "format_version"}
    assert got["format_version"] == M.FORMAT_VERSION and forebay.kinds(out) == kinds_want
    assert not os.path.exists(f"{man}/meta.json") and not os.path.exists(f"{man}/kinds.json")
    roles = dict(zip(_table.tolist(_table.read(f"{man}/{M.COLUMNS_FILE}")["name"]),
                     _table.tolist(_table.read(f"{man}/{M.COLUMNS_FILE}")["role"])))
    assert roles["image"] == "blob" and roles["label"] in ("scalar", "text")
