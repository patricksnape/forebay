import numpy as np
import pytest

import forebay as fb
from forebay.annotations import Attributes
from forebay.spec import (
    Balance,
    Mixture,
    PerBatch,
    RepeatFactor,
    Weight,
    compile_weights,
    rule_groups,
    where_mask,
)


def attrs():
    n = 1000
    # 10 groups of 100.
    g = np.arange(n) % 10
    # 1 = heldout (10%).
    split = (np.arange(n) % 10 == 0).astype(np.int32)
    q = np.linspace(0, 1, n)
    tags = np.empty(n, object)
    for i in range(n):
        # Tag 1 on 2% of rows.
        tags[i] = np.asarray([0, 1] if i < 20 else [0], np.int32)
    return Attributes(
        {"g": g.astype(np.int32), "split": split, "q": q, "tags": tags},
        {
            "g": fb.options.AttrKind.CATEGORY,
            "split": fb.options.AttrKind.CATEGORY,
            "q": fb.options.AttrKind.NUMERIC,
            "tags": fb.options.AttrKind.TAGS,
        },
        {"g": list(range(10)), "split": ["train", "heldout"], "tags": ["common", "rare"]},
        {},
        n,
    )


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


def test_where_matches_numpy_semantics():
    """The SQL-compiled filter gives NumPy's answers: NaN fails all but `!=`, true division, the
    divisor's sign for `%`, chained comparisons, tags lists."""
    a = attrs()
    q = a["q"].copy()
    q[::7] = np.nan
    b = Attributes(
        {**{k: a[k] for k in a.keys()}, "q": q, "x": np.arange(1000) - 500},
        {**a.kinds, "x": fb.options.AttrKind.NUMERIC},
        a.names,
        {},
        1000,
    )
    x, g = b["x"], b["g"]
    with np.errstate(invalid="ignore"):
        cases = {
            "q > 0.5": q > 0.5,
            "q != 0.5": q != 0.5,
            "not q > 0.5": ~(q > 0.5),
            "isnan(q)": np.isnan(q),
            "not isnan(q) and abs(x) < 10": ~np.isnan(q) & (np.abs(x) < 10),
            "x / 3 > 100.2": x / 3 > 100.2,
            "x // 7 == -3": x // 7 == -3,
            "x % 7 == 2": x % 7 == 2,
            "-5 < x <= 5": (-5 < x) & (x <= 5),
            "g not in [0, 1, 2] or split == 'heldout'": ~np.isin(g, [0, 1, 2]) | (b["split"] == 1),
            "tags in ['rare']": np.arange(1000) < 20,
            "x in []": np.zeros(1000, bool),
            "split == 'nonexistent'": np.zeros(1000, bool),
            "x * 2 + 1 >= 3 and q < 0.9": (x * 2 + 1 >= 3) & (q < 0.9),
        }
    for expr, want in cases.items():
        assert np.array_equal(where_mask(expr, b), want), expr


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

    a = Fake(dataset=None, name="x")
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "annotations": [
            {"image_id": 1, "category_id": 3},
            {"image_id": 1, "category_id": 3},
            {"image_id": 1, "category_id": 5},
        ],
        "categories": [{"id": 3, "name": "cat"}, {"id": 5, "name": "dog"}],
    }
    (tmp_path / "c.json").write_text(json.dumps(coco))
    a.from_coco(str(tmp_path / "c.json"))
    t = got[-1][0]
    assert t["objects"] == [["cat", "dog"], []] and t["n_objects"] == [3.0, 0.0]
    ls = [
        {
            "data": {"video": "/data/v1.mp4"},
            "annotations": [
                {
                    "result": [
                        {"type": "choices", "from_name": "scene", "value": {"choices": ["indoor"]}},
                        {
                            "type": "labels",
                            "from_name": "act",
                            "value": {"start": 1.5, "end": 3.0, "labels": ["smile"]},
                        },
                    ]
                }
            ],
        }
    ]
    (tmp_path / "ls.json").write_text(json.dumps(ls))
    a.from_label_studio(str(tmp_path / "ls.json"))
    rows_t, ints_t = got[-2][0], got[-1][0]
    assert (
        rows_t["scene"] == ["indoor"] and ints_t["start"] == [1.5] and ints_t["label"] == ["smile"]
    )
    xml = (
        '<annotations><track id="0" label="smile"><box frame="10" outside="0"/><box frame="11" '
        'outside="0"/><box frame="12" outside="1"/><box frame="20" outside="0"/></track><tag '
        'frame="5" label="blur"/></annotations>'
    )
    (tmp_path / "v.xml").write_text(xml)
    a.from_cvat_video(str(tmp_path / "v.xml"), file="v1.mp4", fps=10)
    it = got[-1][0]
    assert list(zip(it["label"], it["start"], it["end"])) == [
        ("smile", 1.0, 1.2),
        ("smile", 2.0, 2.1),
        ("blur", 0.5, 0.6),
    ]


def video_attrs():
    """3 videos (10 s, 3 s, 7.5 s) with a category; 4 intervals with an action and a score."""
    it = {
        "row": np.array([0, 0, 2, 1]),
        "start": np.array([1.0, 5.0, 0.0, 0.5]),
        "end": np.array([4.0, 9.5, 7.5, 1.5]),
        "action": np.array([0, 1, 1, 0], np.int32),
        "score": np.array([0.9, 0.2, 0.5, 0.7]),
        "kinds": {"action": fb.options.AttrKind.CATEGORY, "score": fb.options.AttrKind.NUMERIC},
        "names": {"action": ["run", "jump"]},
    }
    return Attributes(
        {"duration_s": np.array([10.0, 3.0, 7.5]), "src": np.array([0, 1, 0], np.int32)},
        {"duration_s": fb.options.AttrKind.NUMERIC, "src": fb.options.AttrKind.CATEGORY},
        {"src": ["a", "b"]},
        {"ev": it},
        3,
    )


def test_unit_attributes():
    from forebay.spec import Intervals, TimeWindows, unit_attributes

    a = video_attrs()
    u = unit_attributes(a, Intervals("ev"))
    assert u.rows == 4 and u.row.tolist() == [0, 0, 2, 1]
    assert u["src"].tolist() == [0, 0, 0, 1] and u["action"].tolist() == [0, 1, 1, 0]
    assert np.allclose(u["seconds"], [3.0, 4.5, 7.5, 1.0]) and u["row"].tolist() == [0, 0, 2, 1]
    assert where_mask("action == 'jump' and src == 'a'", u).tolist() == [False, True, True, False]
    w = compile_weights(u, None, Balance("action"))
    assert np.isclose(w[u["action"] == 0].sum(), w[u["action"] == 1].sum())
    assert rule_groups(u, PerBatch("row", k=2)).tolist() == [0, 0, 2, 1]

    # Windows within intervals: 2 s every 1 s; a short interval is one unit; tails (>= 1 s) end at
    # the span's end.
    u = unit_attributes(a, TimeWindows(2.0, stride=1.0, within="ev"))
    spans = list(zip(u.row.tolist(), u.start.tolist(), u.end.tolist()))
    assert spans[:2] == [(0, 1.0, 3.0), (0, 2.0, 4.0)]
    # [1, 4]: 1-3, 2-4; [5, 9.5]: 5-7, 6-8, 7-9; [0, 7.5]: 0-2 .. 5-7 (0.5 s tails < 1 s: none);
    # [0.5, 1.5]: one.
    assert spans[2:5] == [(0, 5.0, 7.0), (0, 6.0, 8.0), (0, 7.0, 9.0)] and spans[10] == (
        2,
        5.0,
        7.0,
    )
    assert spans[-1] == (1, 0.5, 1.5) and len(spans) == 12
    assert u["action"].tolist() == [0, 0] + [1] * 9 + [0]
    u = unit_attributes(a, TimeWindows(2.0, stride=1.0, within="ev", min_tail=0.5))
    assert (0, 7.5, 9.5) in list(
        zip(u.row.tolist(), u.start.tolist(), u.end.tolist())
    ) and u.rows == 14

    # Whole videos follow the Segments rule (len 4, back to back, min tail 2).
    u = unit_attributes(a, TimeWindows(4.0))
    assert list(zip(u.row.tolist(), u.start.tolist(), u.end.tolist())) == [
        (0, 0.0, 4.0),
        (0, 4.0, 8.0),
        (0, 6.0, 10.0),
        (1, 0.0, 3.0),
        (2, 0.0, 4.0),
        (2, 3.5, 7.5),
    ]
    with pytest.raises(ValueError):
        unit_attributes(a, Intervals("nope"))


def test_clip_windows():
    """The image engine's frame clips (`forebay._clips`, compiled from `Clips(group=)`) split into
    fixed windows."""
    from forebay._clips import ClipExtra, ClipUnits, FrameClips

    box = (0.0, 0.0, 10.0, 10.0)
    u = ClipUnits(first=[0, 100, 200], rows=[50, 5, 20], box=[box] * 3, extra_row=[7, 8, 9])
    cl = FrameClips(8, u, window_stride=8).windowed()
    # 50 rows: 0, 8, .. 40 (6 full; 2-row tail < 4: none); 5 rows: one short window; 20 rows: 0, 8
    # + tail 12.
    assert list(zip(cl.units.first, cl.units.rows)) == [
        (0, 8),
        (8, 8),
        (16, 8),
        (24, 8),
        (32, 8),
        (40, 8),
        (100, 5),
        (200, 8),
        (208, 8),
        (212, 8),
    ]
    assert cl.units.window_of == (0,) * 6 + (1, 2, 2, 2) and cl.units.extra_row == (7,) * 6 + (
        8,
        9,
        9,
        9,
    )
    assert cl.window_stride is None
    assert len(FrameClips(8, ClipUnits([0], [50], [box]), window_stride=2).windowed().units) == 22
    with pytest.raises(TypeError, match="ClipUnits"):
        FrameClips(8, [(0, 50, box)])
    with pytest.raises(ValueError, match="one per unit"):
        ClipUnits([0, 1], [2, 2], [box, box], extra_row=[0])
    with pytest.raises(TypeError, match="forebay.DType.FLOAT32"):
        ClipExtra("flow", "float32", (2,))
