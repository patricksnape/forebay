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
    """The image lane's own batch["label"] codes a string label column by sorted value, as forebay.Fields does."""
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

    plan = forebay.Plan(forebay.Dataset(out), global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE)
    lane = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((32, 32))).to_numpy()
    fields = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(forebay.Resize((32, 32))).to_numpy()
    expected = {"bird": 0, "cat": 1, "dog": 2}
    for (_, a), (_, b) in zip(lane, fields):
        want = [expected[names[r]] for r in a["row"]]
        assert np.asarray(a["label"]).tolist() == want
        assert np.asarray(b["label"]).tolist() == want
        if a["position"][-1] + 1 >= len(names):
            break
    assert forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(224), forebay.HFlip()).attributes().names["label"] == ["bird", "cat", "dog"]
