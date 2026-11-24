import numpy as np
import pytest

from forebay.annotations import Attributes
from forebay.spec import Balance, Mixture, PerBatch, RepeatFactor, Weight, compile_weights, rule_groups, where_mask


def attrs():
    n = 1000
    g = np.arange(n) % 10                      # 10 groups of 100
    split = (np.arange(n) % 10 == 0).astype(np.int32)  # 1 = heldout (10%)
    q = np.linspace(0, 1, n)
    tags = np.empty(n, object)
    for i in range(n):
        tags[i] = np.asarray([0, 1] if i < 20 else [0], np.int32)  # tag 1 on 2% of rows
    return Attributes({"g": g.astype(np.int32), "split": split, "q": q, "tags": tags},
                      {"g": "category", "split": "category", "q": "numeric", "tags": "tags"},
                      {"g": list(range(10)), "split": ["train", "heldout"], "tags": ["common", "rare"]}, {}, n)


def test_where():
    a = attrs()
    m = where_mask("split == 'train' and q > 0.5", a)
    assert m.sum() == ((a["split"] == 0) & (a["q"] > 0.5)).sum()
    assert where_mask("g in [1, 2]", a).sum() == 200
    assert where_mask("tags == 'rare'", a).sum() == 20
    assert where_mask("'rare' in tags", a).sum() == 20
    assert where_mask("'rare' not in tags", a).sum() == 980
    with pytest.raises(ValueError):
        where_mask("__import__('os')", a)
    with pytest.raises(ValueError):
        where_mask("nope > 1", a)


def test_weights():
    a = attrs()
    # Balance over unequal groups: equalised.
    w = compile_weights(a, "q > 0.95 or g == 0", Balance("g"))
    per = np.bincount(a["g"], weights=w, minlength=10)
    assert np.allclose(per, per[0])
    # Mixture proportion: heldout gets exactly 30% of the epoch.
    w = compile_weights(a, None, Mixture("split", proportion={"heldout": 0.3}))
    assert abs(w[a["split"] == 1].sum() / w.sum() - 0.3) < 1e-9 and abs(w.sum() - 1000) < 1e-6
    # Mixture repeat: absolute (epoch grows).
    w = compile_weights(a, None, Mixture("split", repeat={"heldout": 3}))
    assert abs(w.sum() - (900 + 300)) < 1e-6
    # RepeatFactor on tags: rare rows weighted sqrt(thresh / f).
    w = compile_weights(a, None, RepeatFactor("tags", 0.08))
    assert np.allclose(w[:20], np.sqrt(0.08 / 0.02) * w[20])
    # Weight(numeric) and products.
    w = compile_weights(a, None, Weight("q") * Balance("g"))
    assert w[0] == 0 and w[-1] > 0
    with pytest.raises(ValueError):
        Mixture("split", proportion={"heldout": 0.1}, repeat={"heldout": 2})


def test_rule_groups():
    a = attrs()
    r = PerBatch("g", k=4)
    assert r.spec() == "perbatch:4"
    g = rule_groups(a, r)
    assert g.dtype == np.uint32 and g.max() == 9


def test_importers_parse(tmp_path, monkeypatch):
    """COCO / Label Studio / CVAT parsers feed from_table with the right tables."""
    import json

    from forebay import annotations as A

    got = []

    class Fake(A.Annotator):
        def __post_init__(self):
            pass

        def from_table(self, table, on, columns=None, start=None, end=None, match="exact"):
            got.append((dict(table), columns, start, end, match))
            return self

    a = Fake(ds=None, name="x")
    coco = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
            "annotations": [{"image_id": 1, "category_id": 3}, {"image_id": 1, "category_id": 3},
                            {"image_id": 1, "category_id": 5}],
            "categories": [{"id": 3, "name": "cat"}, {"id": 5, "name": "dog"}]}
    (tmp_path / "c.json").write_text(json.dumps(coco))
    a.from_coco(str(tmp_path / "c.json"))
    t = got[-1][0]
    assert t["objects"] == [["cat", "dog"], []] and t["n_objects"] == [3.0, 0.0]
    ls = [{"data": {"video": "/data/v1.mp4"}, "annotations": [{"result": [
        {"type": "choices", "from_name": "scene", "value": {"choices": ["indoor"]}},
        {"type": "labels", "from_name": "act", "value": {"start": 1.5, "end": 3.0, "labels": ["smile"]}}]}]}]
    (tmp_path / "ls.json").write_text(json.dumps(ls))
    a.from_label_studio(str(tmp_path / "ls.json"))
    rows_t, ints_t = got[-2][0], got[-1][0]
    assert rows_t["scene"] == ["indoor"] and ints_t["start"] == [1.5] and ints_t["label"] == ["smile"]
    xml = ('<annotations><track id="0" label="smile"><box frame="10" outside="0"/><box frame="11" outside="0"/>'
           '<box frame="12" outside="1"/><box frame="20" outside="0"/></track><tag frame="5" label="blur"/></annotations>')
    (tmp_path / "v.xml").write_text(xml)
    a.from_cvat_video(str(tmp_path / "v.xml"), file="v1.mp4", fps=10)
    it = got[-1][0]
    assert list(zip(it["label"], it["start"], it["end"])) == [("smile", 1.0, 1.2), ("smile", 2.0, 2.1), ("blur", 0.5, 0.6)]
