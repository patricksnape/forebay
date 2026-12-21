"""A loop that ends with an error closes its lanes, and the same process opens a fresh loop that
starts over.

Every lane is stopped (every lane signalled before any is waited for, so a helper thread waiting in
a lane's `next` returns) and closed when their loop ends. A loop that raised leaves no thread or
buffer behind that a second loop of the same pipeline, or a new pipeline, would wait for."""

from __future__ import annotations

import sys
from typing import Any, Callable

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer
from forebay.tuning import Loader

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """A token corpus of ids 0..4999, 16 grey PNGs, 16 rows of a float32 (4, 3) tensor, and 16
    ragged float32 arrays of i rows of 3."""
    root = tmp_path_factory.mktemp("close")
    np.save(root / "ids.npy", np.arange(5000, dtype=np.int32))
    text = forebay.index.tokens(str(root / "text"), str(root / "ids.npy"))
    images, tensors = [], []
    for i in range(16):
        f = root / f"{i}.png"
        Image.new("RGB", (16, 16), (i, i, i)).save(f)
        images.append(str(f))
        t = root / f"{i}.bin"
        t.write_bytes((np.arange(12, dtype=np.float32) + 100 * i).tobytes())
        tensors.append(str(t))
    forebay.index.table(
        str(root / "images"),
        {"image": images, "label": list(range(16))},
        file_columns={"image": forebay.index.File()},
    )
    forebay.index.table(
        str(root / "tensors"),
        {"t": tensors, "label": list(range(16))},
        file_columns={"t": forebay.index.File()},
    )
    forebay.index.table(
        str(root / "both"),
        {"image": images, "t": tensors, "label": list(range(16))},
        file_columns={"image": forebay.index.File(), "t": forebay.index.File()},
    )
    writer.write(
        str(root / "npy"),
        {"emb": writer.Tensor(forebay.DType.FLOAT32, (None, 3)), "label": np.int64},
        [{"emb": [np.full((i, 3), i, np.float32) for i in range(16)], "label": list(range(16))}],
    )
    return {
        "tokens": text.dataset.dataset_dir,
        "images": str(root / "images"),
        "tensors": str(root / "tensors"),
        "both": str(root / "both"),
        "decoder": str(root / "npy"),
    }


def _plan(uri: str, **kw: Any) -> forebay.Plan:
    return forebay.Plan(forebay.Dataset(uri), global_batch_size=4, seed=3, **kw)


PIPELINES: dict[str, tuple[Callable[[str], forebay.Pipeline], str]] = {
    "decoder": (lambda uri: forebay.Pipeline(_plan(uri), forebay.Tensor("emb")), "emb"),
    "tokens": (
        lambda uri: forebay.Pipeline(_plan(uri, units=forebay.TokenWindows(16)), forebay.Tokens()),
        "tokens",
    ),
    "images": (
        lambda uri: forebay.Pipeline(_plan(uri), forebay.Image()).transform(forebay.Resize((8, 8))),
        "image",
    ),
    "tensors": (
        lambda uri: forebay.Pipeline(
            _plan(uri), forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(4, 3))
        ),
        "t",
    ),
}


def _raise_on_step_2() -> Callable[[dict[str, Any]], dict[str, Any]]:
    calls = [0]

    def f(batch: dict[str, Any]) -> dict[str, Any]:
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("bad batch")
        return batch

    return f


def _take(pipe: forebay.Pipeline, key: str, n: int) -> list[np.ndarray]:
    it = pipe.steps()
    try:
        return [np.asarray(next(it)[1][key]).copy() for _ in range(n)]
    finally:
        it.close()


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("kind", sorted(PIPELINES))
def test_a_loop_that_raised_is_closed_and_the_process_reopens(
    data: dict[str, str], kind: str, prefetch: int
) -> None:
    make, key = PIPELINES[kind]
    uri = data[kind]
    tuning = forebay.Tuning(loader=Loader(prefetch=prefetch))
    pipe = make(uri).map(_raise_on_step_2()).to_numpy(tuning=tuning)
    it = pipe.steps()
    got = [np.asarray(next(it)[1][key]).copy() for _ in range(2)]
    with pytest.raises(RuntimeError, match="bad batch"):
        next(it)
    it.close()
    # The failed loop's lanes are closed: nothing of theirs still runs or holds buffers.
    for lane in pipe._state["stats"]["lanes"]:
        assert not hasattr(lane, "next"), "the stats keep snapshots, not lanes"
    want = _take(make(uri).to_numpy(), key, 3)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)
    # The same pipeline resumes from its checkpoint (step 2), which the error left unchanged.
    state = pipe.state_dict()
    assert state["step"] == 2
    pipe.load_state_dict(state)
    again = pipe.steps()
    try:
        step, b = next(again)
    finally:
        again.close()
    assert step == 2
    np.testing.assert_array_equal(np.asarray(b[key]), want[2])


@pytest.mark.parametrize("kind", sorted(PIPELINES))
def test_a_loop_closed_early_many_times_leaves_nothing_waiting(
    data: dict[str, str], kind: str
) -> None:
    """Fifty loops of one batch each, with two batches produced ahead: each close stops a helper
    thread that may be waiting in the lane's `next`, and the next loop starts at once."""
    make, key = PIPELINES[kind]
    tuning = forebay.Tuning(loader=Loader(prefetch=2))
    first = None
    for _ in range(50):
        pipe = make(data[kind]).to_numpy(tuning=tuning)
        it = pipe.steps()
        b = np.asarray(next(it)[1][key]).copy()
        it.close()
        if first is None:
            first = b
        np.testing.assert_array_equal(b, first)


def test_close_signals_before_it_waits_for_the_lane(data: dict[str, str]) -> None:
    """`stop` needs no lock, `close` twice is the same as once, and a closed lane refuses calls."""
    pipe = PIPELINES["tensors"][0](data["tensors"]).to_numpy()
    lanes: list[Any] = []
    gen = pipe._iter_tensors(lanes)
    next(gen)
    lane = lanes[0]
    lane.stop()
    lane.close()
    lane.close()
    with pytest.raises(RuntimeError, match="the tensor engine is closed"):
        lane.next()
    gen.close()


def test_a_decode_lane_stops_closes_and_refuses_calls(data: dict[str, str]) -> None:
    """A decode lane's `stop` wakes a pending `next`, `close` joins its threads, and a closed lane
    refuses calls."""
    from forebay import _forebay

    lane = _forebay.DecodeLane("npy", "emb", data["decoder"], 4, {})
    assert lane.next()[0] == 0
    lane.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        lane.next()
    lane.close()
    lane.close()
    with pytest.raises(RuntimeError, match="the decode engine is closed"):
        lane.next()


#: Pipelines whose loops end in an error, built in a subprocess from the `data` fixture's `d`.
LEAKS = {
    "images": "forebay.Pipeline(plan(d['images']), forebay.Image())"
    ".transform(forebay.Resize((64, 64)))",
    "tensors": "forebay.Pipeline(plan(d['tensors']), "
    "forebay.Tensor('t', dtype=forebay.DType.FLOAT32, shape=(4, 3)))",
    "join": "forebay.Pipeline(plan(d['both']), forebay.Image(), "
    "forebay.Tensor('t', dtype=forebay.DType.FLOAT32, shape=(4, 3)))"
    ".transform(forebay.Resize((64, 64)))",
    "decoder": "forebay.Pipeline(plan(d['decoder']), forebay.Tensor('emb'))",
    "python": "forebay.Pipeline(plan(d['images']), "
    "forebay.Python(lambda s: {'n': s['row']}, columns=['image']))",
}


@pytest.mark.skipif(sys.platform != "linux", reason="reads the resident set from /proc/self/statm")
@pytest.mark.parametrize("kind", sorted(LEAKS))
def test_a_closed_loop_in_a_reference_cycle_holds_no_memory(
    data: dict[str, str], kind: str
) -> None:
    """Twenty loops that end in an error, each pipeline kept alive in a reference cycle with its
    traceback (as a test's `excinfo` keeps it), with the cycle collector off: the lanes are freed
    when the loop ends, so the process's resident memory stays flat (a lane holds its read arena and
    buffers: tens of MiB each)."""
    import os
    import subprocess
    import textwrap

    code = f"""
        import gc, warnings
        warnings.simplefilter("ignore")
        import forebay
        gc.disable()
        d = {data!r}
        def plan(uri):
            return forebay.Plan(forebay.Dataset(uri), global_batch_size=4, seed=3)
        def rss():
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * 4096 / 2**20
        kept, sizes = [], []
        for i in range(20):
            pipe = {LEAKS[kind]}
            def fail(b):
                raise ValueError("bad batch")
            try:
                for _ in pipe.map(fail).to_numpy().steps():
                    pass
            except ValueError as e:
                kept.append((pipe, e, e.__traceback__))  # (a cycle: the frames hold the pipeline)
            sizes.append(rss())
            if min(sizes[-3:]) - sizes[0] > 1024:  # (a lane kept per loop: stop before the machine runs short)
                break
        # (what stays: the lowest of the last five loops against the lowest of the first five; memory a loop is
        # still giving back as it is sampled shows in one sample, not in all five)
        grew = min(sizes[-5:]) - min(sizes[:5])
        print("ok" if len(sizes) == 20 and grew < 64 else f"grew {{grew:.0f}} MiB: {{[round(s) for s in sizes]}}")
        """  # noqa: E501
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", (out.stdout, out.stderr[-3000:])
