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
