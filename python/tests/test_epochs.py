"""forebay.Epochs: a pipeline as a trainer's data loader. One epoch per pass, its length the steps
left after a resume, the epoch and position as checkpoint state, set_epoch, and evaluation passes
that stay on one epoch."""

import dataclasses
import warnings

import numpy as np
import pytest
from PIL import Image

import forebay


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    d = tmp_path_factory.mktemp("epochs")
    paths = []
    for i in range(20):
        p = d / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (12, 12, 3), np.uint8)).save(p)
        paths.append(str(p))
    forebay.index.table(
        str(d / "ds"),
        {"image": paths, "label": [0] * 20},
        file_columns={"image": forebay.index.File()},
    )
    plan = forebay.Plan(forebay.Dataset(str(d / "ds")), global_batch_size=4, seed=0)
    return (
        forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(8)).to_numpy()
    )


def _rows(batches):
    return [np.asarray(b["row"]).tolist() for b in batches]


def test_a_pass_is_one_epoch_and_the_next_pass_the_next(pipe):
    ep = forebay.Epochs(pipe)
    assert len(ep) == 5
    first = _rows(ep)
    assert ep.epoch == 1 and len(first) == 5
    assert sorted(r for b in first for r in b) == list(range(20))
    second = _rows(ep)
    # Epoch 1: another order.
    assert len(second) == 5 and second != first
    assert "epoch=2" in repr(ep) and "max_failures" in repr(ep)


def test_a_checkpoint_resumes_at_its_step_with_the_same_samples(pipe):
    ep = forebay.Epochs(pipe)
    run = []
    for i, b in enumerate(ep):
        run.append(np.asarray(b["row"]).tolist())
        if i == 1:
            state = ep.state_dict()
    whole = forebay.Epochs(pipe)
    whole.load_state_dict(state)
    # WHOLE, the default: as a DataLoader's length.
    assert whole.epoch == 0 and len(whole) == 5
    rest = forebay.Epochs(pipe, length=forebay.EpochLength.LEFT)
    rest.load_state_dict(state)
    # LEFT: the steps left in the epoch it resumes.
    assert rest.epoch == 0 and len(rest) == 3
    assert _rows(rest) == run[2:]
    # The next epoch, whole.
    assert len(rest) == 5 and rest.epoch == 1


def test_a_checkpoint_after_an_epoch_s_last_batch_resumes_at_the_next_epoch(pipe):
    ep = forebay.Epochs(pipe)
    list(ep)
    state = ep.state_dict()
    rest = forebay.Epochs(pipe)
    rest.load_state_dict(state)
    assert rest.epoch == 1 and len(rest) == 5
    assert _rows(rest) == _rows(forebay.Epochs(pipe, epoch=1))


def test_set_epoch_and_evaluation_passes(pipe):
    ep = forebay.Epochs(pipe)
    ep.set_epoch(3)
    three = _rows(ep)
    assert three == _rows(forebay.Epochs(pipe, epoch=3))
    ev = forebay.Epochs(pipe, advance=False)
    assert _rows(ev) == _rows(ev) and ev.epoch == 0


def _plan(pipe, **kw):
    return forebay.Plan(pipe.plan.dataset, global_batch_size=8, seed=0, **kw)


def _epoch_rows(plan, epoch=0):
    p = forebay.Pipeline(plan, forebay.Image()).transform(forebay.CenterCrop(8)).to_numpy()
    return [np.asarray(b["row"]).tolist() for _, b in p.epoch(epoch)]


def test_a_plan_in_order_counts_every_sample_once(pipe):
    """20 rows in batches of 8: without shuffling, the last batch is the 4 that are left."""
    rows = _epoch_rows(_plan(pipe, shuffle=forebay.Shuffle.NONE))
    assert [len(b) for b in rows] == [8, 8, 4]
    assert sum(rows, []) == list(range(20))
    # A shuffled plan fills the batch from the next epoch, and so does last=WRAP.
    assert [len(b) for b in _epoch_rows(_plan(pipe))] == [8, 8, 8]
    wrap = _plan(pipe, shuffle=forebay.Shuffle.NONE, last=forebay.Last.WRAP)
    assert [len(b) for b in _epoch_rows(wrap)] == [8, 8, 8]


def test_the_default_last_follows_a_replaced_shuffle(pipe):
    """An evaluation plan made from the training plan ends as an evaluation."""
    train = _plan(pipe)
    val = dataclasses.replace(train, shuffle=forebay.Shuffle.NONE)
    assert sum(len(b) for b in _epoch_rows(val)) == 20


def test_an_evaluation_that_repeats_samples_warns_once(pipe):
    def loader(advance=False, **kw):
        p = forebay.Pipeline(_plan(pipe, **kw), forebay.Image())
        return forebay.Epochs(p.transform(forebay.CenterCrop(8)).to_numpy(), advance=advance)

    ep = loader()
    with pytest.warns(UserWarning, match="20 samples.*last batch of 8.*count twice"):
        next(iter(ep))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        next(iter(ep))
        next(iter(loader(shuffle=forebay.Shuffle.NONE)))
        next(iter(loader(last=forebay.Last.WRAP)))
        next(iter(loader(advance=True)))


def test_where_takes_the_class_column(tmp_path):
    """`class` is a Python keyword, and the column that folder templates write."""
    for c in ("cat", "dog"):
        (tmp_path / "img" / c).mkdir(parents=True)
        for i in range(3):
            a = np.zeros((8, 8, 3), np.uint8)
            Image.fromarray(a).save(tmp_path / "img" / c / f"{i}.png")
    forebay.index.files(
        tmp_path / "ds",
        str(tmp_path / "img" / "*" / "*.png"),
        fields_from_path=forebay.index.PARENT,
    )
    ds = forebay.Dataset(tmp_path / "ds")

    def rows(where):
        plan = forebay.Plan(ds, global_batch_size=2, shuffle=forebay.Shuffle.NONE, where=where)
        p = forebay.Pipeline(plan, forebay.Fields("label")).to_numpy()
        return sorted(r for _, b in p.epoch(0) for r in np.asarray(b["row"]).tolist())

    assert rows("class == 'dog'") == [3, 4, 5]
    assert rows("class in ['cat'] and label == 0") == [0, 1, 2]
    assert rows("not class == 'dog'") == [0, 1, 2]
    with pytest.raises(ValueError, match="is not a Python expression"):
        rows("class = 'dog'")
