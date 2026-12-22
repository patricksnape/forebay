"""`Plan.quality`, and the measures check(), diversity(), tradeoffs() and the report share."""

import warnings

import forebay
import numpy as np
import pytest
from forebay.options import Severity, Shuffle, Verdict
from forebay.quality import spread

ROWS, CLASSES = 4096, 8


@pytest.fixture(scope="module")
def by_class(tmp_path_factory):
    """Labels alone, stored sorted by class."""
    d = str(tmp_path_factory.mktemp("quality") / "ds")
    forebay.index.table(d, {"label": np.arange(ROWS) * CLASSES // ROWS})
    return d


def _plan(uri, batch=256, **kw):
    return forebay.Plan(forebay.Dataset(uri), global_batch_size=batch, seed=0, **kw)


def _poor(plan, **kw):
    return {m.name for m in plan.quality(**kw).poor}


def test_a_global_shuffle_is_as_good_as_a_true_one(by_class):
    for ranks in (1, 4):
        q = _plan(by_class, world_size=ranks).quality()
        assert q.ok and not q.poor, q.text()
        assert {"coverage", "epochs", "order", "mixing", "neighbours"} <= {m.name for m in q}
        assert ("ranks" in {m.name for m in q}) == (ranks > 1)


def test_an_unshuffled_plan_is_poor(by_class):
    assert {"epochs", "order", "mixing"} <= _poor(_plan(by_class, shuffle=Shuffle.NONE))


def test_a_batch_with_every_class_can_still_mix_badly(by_class):
    """Distinct classes alone score such a plan as a shuffle."""
    pipe = forebay.Pipeline(
        _plan(by_class, 1024, shuffle=forebay.Runs(32)), forebay.Fields("label")
    )
    d = pipe.diversity(windows=2, steps=4)
    assert d["diversity_min"] > 0.85
    assert d["spread_max"] is not None and d["spread_max"] > 3
    assert "mixing" in _poor(pipe.plan)


def test_the_spread_of_a_true_shuffle_is_one():
    r = np.random.default_rng(0)
    codes, step = np.arange(20_000) % 10, np.arange(20_000) // 200
    want = np.ones(10)
    ratios = [spread(r.permutation(codes), step, want)[0] for _ in range(20)]
    assert 0.9 < np.mean(ratios) < 1.1
    assert spread(np.sort(codes), step, want)[0] > 50


def test_weights_and_where_set_what_is_expected(by_class):
    balanced = _plan(by_class, where="label < 3", weights=forebay.Balance("label"))
    assert not _poor(balanced), balanced.quality().text()


def test_by_names_a_column_that_exists(by_class):
    with pytest.raises(ValueError, match="no such attribute"):
        _plan(by_class).quality(by="camera")


def _issues(plan, *sources):
    pipe = forebay.Pipeline(plan, *(sources or (forebay.Fields("label"),)))
    return {i.title: i for i in pipe.check(print_report=False, raise_on=None)}


def test_check_reports_bad_mixing(by_class):
    title = "batches mix badly"
    assert title not in _issues(_plan(by_class))
    runs = _plan(by_class, shuffle=forebay.Runs(64))
    assert _issues(runs)[title].severity is Severity.WARNING
    # The order an evaluation wants.
    assert _issues(_plan(by_class, shuffle=Shuffle.NONE))[title].severity is Severity.INFO


def test_check_reports_a_batch_larger_than_an_epoch(by_class):
    assert "the batch is larger than an epoch" in _issues(_plan(by_class, ROWS * 2))


@pytest.fixture(scope="module")
def with_missing(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("missing") / "ds")
    labels = [None if i % 4 == 0 else ("cat", "dog")[i % 2] for i in range(400)]
    score = [float("nan") if i % 10 == 0 else float(i) for i in range(400)]
    forebay.index.table(d, {"label": labels, "score": score})
    return d


@pytest.mark.parametrize(
    ("where", "kept"),
    [
        ("label != None", 300),
        ("label is not None", 300),
        ("label == None", 100),
        ("label != -1", 300),
        ("label == -1", 100),
        ("score != None", 360),
        ("score == None", 40),
        ("label != None and score > 200", 150),
    ],
)
def test_where_tells_missing_values_apart(with_missing, where, kept):
    plan = _plan(with_missing, 10, where=where, last=forebay.Last.PARTIAL)
    codes = np.asarray(forebay.attributes(plan.dataset)["label"])
    end = plan.epoch_bounds(0)[1]
    rows = np.unique(plan.view(steps=end).samples["row"])
    if where == "label != None and score > 200":
        want = [i for i in range(400) if codes[i] >= 0 and i % 10 and i > 200]
        assert rows.tolist() == want
    else:
        assert len(rows) == kept


def test_where_says_it_is_python(with_missing):
    with pytest.raises(ValueError, match="not a Python expression"):
        _plan(with_missing, 10, where="label IS NOT NULL").view(steps=1)
    with pytest.raises(ValueError, match="only compares with =="):
        _plan(with_missing, 10, where="label < None").view(steps=1)


def test_check_reports_missing_labels(with_missing):
    title = "'label' has missing values"
    assert "100 of 400 rows" in _issues(_plan(with_missing, 10))[title].detail
    assert title not in _issues(_plan(with_missing, 10, where="label != None"))
    chosen = forebay.Fields("label", missing=-100)
    assert title not in _issues(_plan(with_missing, 10), chosen)


@pytest.fixture
def images(tmp_path):
    from PIL import Image

    for i in range(12):
        d = tmp_path / "images" / f"c{i % 3}"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (i, i, i)).save(d / f"{i}.{'JPEG' if i > 9 else 'jpg'}", "JPEG")
    return tmp_path


def test_indexing_warns_of_files_the_pattern_leaves_out(images):
    with pytest.warns(UserWarning, match="leaves out 2 of the same format, named .JPEG"):
        forebay.index.files(str(images / "a"), str(images / "images/**/*.jpg"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forebay.index.files(str(images / "b"), str(images / "images/**/*.*"))
    with pytest.raises(ValueError, match="a pattern inside a list"):
        forebay.index.files(str(images / "c"), [str(images / "images/**/*.jpg")])


def test_check_reports_files_that_are_gone(images):
    ds = forebay.index.files(str(images / "ds"), str(images / "images/**/*.*")).dataset
    plan = forebay.Plan(ds, global_batch_size=4, seed=0)
    assert "files are missing" not in _issues(plan, forebay.Image())
    (images / "images/c0/0.jpg").unlink()
    issue = _issues(plan, forebay.Image())["files are missing"]
    assert "1 of the 12" in issue.detail and issue.detail.endswith("0.jpg")


def test_other_orders_are_compared_whatever_the_source(by_class, tmp_path):
    from forebay.tools.plan_report import YOURS, compare

    pipe = forebay.Pipeline(_plan(by_class, shuffle=Shuffle.NONE), forebay.Fields("label"))
    own, shuffled = (
        pipe.view(steps=1, **kw).samples["row"].tolist() for kw in ({}, {"shuffle": Shuffle.GLOBAL})
    )
    assert own == list(range(256)) and shuffled != own

    rows = pipe.tradeoffs([{}, {"shuffle": Shuffle.GLOBAL}])
    assert rows[0]["spread"] > 3 and rows[1]["spread"] < 1.5
    assert "spread" in rows.text()

    html = tmp_path / "r.html"
    r = compare(pipe, epochs=2, html_path=str(html))
    assert next(iter(r)) == YOURS and "global shuffle" in r
    assert "Is your plan well shuffled?" in html.read_text()


def test_the_report_says_how_the_files_are_stored(images):
    from forebay.tools.plan_report import compare

    ds = forebay.index.files(
        str(images / "ds"),
        str(images / "images/**/*.*"),
        fields_from_path=forebay.index.IMAGE_FOLDER,
    ).dataset
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=4, seed=0), forebay.Image())
    compare(pipe.transform(forebay.CenterCrop(32)), epochs=2, html_path=str(images / "r.html"))
    assert "stored sorted by label" in (images / "r.html").read_text()


def test_diversity_without_labels_says_so(tmp_path):
    forebay.index.table(str(tmp_path / "ds"), {"score": np.linspace(0, 1, 64)})
    plan = _plan(str(tmp_path / "ds"), 8)
    pipe = forebay.Pipeline(plan, forebay.Fields("score"))
    with pytest.raises(ValueError, match="no labels"):
        pipe.diversity()
    assert "mixing" not in {m.name for m in plan.quality()}


def test_verdicts_order_from_good_to_poor():
    assert [v.value for v in Verdict] == ["ok", "note", "poor"]
