"""What a loop receives does not depend on the payload's structure: a custom collate or map that
returns a tuple gets the same epoch end and the same failure accounting as a dict, and a replaced
sample is named by what it holds."""

import numpy as np
import pytest
from PIL import Image

import forebay


@pytest.fixture
def nine(tmp_path):
    """Nine images whose pixels are their row numbers, in storage order."""
    for i in range(9):
        d = tmp_path / "img" / "a"
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(d / f"{i}.png")
    return forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "img" / "a" / "*.png")).dataset


def _plan(ds):
    return forebay.Plan(
        ds, global_batch_size=4, shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL
    )


def test_a_partial_epoch_ends_short_whatever_the_payload(nine):
    p = _plan(nine)
    as_dict = [
        b["x"].tolist()
        for _, b in forebay.Pipeline(p, forebay.Python(lambda s: {"x": s["row"]}))
        .to_numpy()
        .epoch(0)
    ]
    as_tuple = [
        b[0].tolist()
        for _, b in forebay.Pipeline(p, forebay.Python(lambda s: (s["row"], s["row"])))
        .to_numpy()
        .epoch(0)
    ]
    mapped = [
        len(b[0])
        for _, b in forebay.Pipeline(p, forebay.Image())
        .map(lambda b: (b["image"], b["row"]))
        .to_numpy()
        .epoch(0)
    ]
    assert as_dict == as_tuple == [[0, 1, 2, 3], [4, 5, 6, 7], [8]] and mapped == [4, 4, 1]


def _fails_on_one(out):
    def fn(s):
        if s["row"] == 1:
            raise ValueError("bad sample")
        return out(s)

    return fn


@pytest.mark.parametrize(
    "out", [lambda s: {"x": s["row"]}, lambda s: (s["row"],)], ids=["dict", "tuple"]
)
def test_a_failed_sample_raises_whatever_the_payload(nine, out):
    p = forebay.Pipeline(
        _plan(nine), forebay.Python(_fails_on_one(out), on_error=forebay.OnError.REPLACE)
    )
    with pytest.raises(RuntimeError, match="max_failures=0"):
        next(iter(p.to_numpy(max_failures=0).epoch(0)))


def test_a_replaced_sample_is_named_by_what_it_holds(nine):
    p = forebay.Pipeline(
        _plan(nine),
        forebay.Python(_fails_on_one(lambda s: {"x": s["row"]}), on_error=forebay.OnError.REPLACE),
    )
    with pytest.warns(RuntimeWarning, match="failed"):
        _, b = next(iter(p.to_numpy().epoch(0)))
    # (the failed slot holds the next sample that succeeded, the engine lanes' policy)
    assert b["x"].tolist() == b["row"].tolist() == [0, 2, 2, 3] and b["failures"] == 1


def test_python_batches_become_torch_tensors_on_the_cpu(nine):
    torch = pytest.importorskip("torch")
    p = _plan(nine)
    # No CUDA needed for a CPU destination.
    for kw in ({}, {"device": "cpu"}):
        _, b = next(
            iter(
                forebay.Pipeline(p, forebay.Python(lambda s: {"x": s["row"]}, **kw))
                .to_torch("cpu")
                .epoch(0)
            )
        )
        assert isinstance(b["x"], torch.Tensor) and b["x"].tolist() == [0, 1, 2, 3]


def test_a_rank_with_no_items_left_gets_an_empty_batch_of_the_same_structure(nine):
    """Nine rows over two ranks, batches of four: rank 1's last batch is empty, and keeps the
    function's structure, so the ranks stay on the same step."""
    sizes = {}
    for rank in (0, 1):
        plan = forebay.Plan(
            nine,
            global_batch_size=4,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
            world_size=2,
            rank=rank,
        )
        bs = [
            b
            for _, b in forebay.Pipeline(plan, forebay.Python(lambda s: {"x": s["row"]}))
            .to_numpy()
            .epoch(0)
        ]
        sizes[rank] = [len(b["x"]) for b in bs]
        assert all(len(b["row"]) == len(b["x"]) for b in bs)
    assert sizes == {0: [2, 2, 1], 1: [2, 2, 0]}


def test_a_rank_with_no_items_at_all_still_gets_its_batch(tmp_path):
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / "0.png")
    ds = forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "*.png")).dataset
    plan = forebay.Plan(
        ds,
        global_batch_size=2,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
        world_size=2,
        rank=1,
    )
    ((_, b),) = list(
        forebay.Pipeline(plan, forebay.Python(lambda s: (s["row"], {"y": s["row"]})))
        .to_numpy()
        .epoch(0)
    )
    assert len(b[0]) == 0 and len(b[1]["y"]) == 0
