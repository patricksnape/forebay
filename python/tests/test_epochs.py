"""forebay.Epochs: a pipeline as a trainer's data loader. One epoch per pass, its length the steps
left after a resume, the epoch and position as checkpoint state, set_epoch, and evaluation passes
that stay on one epoch."""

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
    assert len(second) == 5 and second != first  # (epoch 1: another order)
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
    assert whole.epoch == 0 and len(whole) == 5  # (WHOLE, the default: as a DataLoader's length)
    rest = forebay.Epochs(pipe, length=forebay.EpochLength.LEFT)
    rest.load_state_dict(state)
    assert rest.epoch == 0 and len(rest) == 3  # (LEFT: the steps left in the epoch it resumes)
    assert _rows(rest) == run[2:]
    assert len(rest) == 5 and rest.epoch == 1  # (the next epoch, whole)


def test_a_checkpoint_after_an_epoch_s_last_batch_resumes_at_the_next_epoch(pipe):
    ep = forebay.Epochs(pipe)
    list(ep)  # (the whole epoch 0)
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
