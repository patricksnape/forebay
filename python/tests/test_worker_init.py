"""forebay.Python(worker_init=): per-thread state, built once per worker thread and passed to fn."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

import forebay
from forebay import writer
from forebay.python_stage import Worker


def _plan(tmp_path: Path) -> forebay.Plan:
    with writer.Writer(str(tmp_path / "ds"), {"x": writer.Blob()}) as w:
        w.write({"x": [np.float32(i).tobytes() for i in range(64)]})
    return forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=8, seed=1)


def test_worker_init_runs_once_per_thread_and_feeds_fn(tmp_path: Path) -> None:
    made: list[tuple[int, int, int]] = []
    lock = threading.Lock()

    # A stateful object each thread owns.
    class Scale:
        def __init__(self, worker: Worker) -> None:
            self.worker, self.calls = worker, 0
            with lock:
                made.append((worker.id, worker.count, threading.get_ident()))

        def __call__(self, v: float) -> float:
            self.calls += 1
            return v * 2

    def fn(sample: dict, scale: Scale) -> dict:
        return {
            "y": np.float32(scale(np.frombuffer(sample["x"], np.float32)[0])),
            "w": scale.worker.id,
        }

    tuning = forebay.Tuning(python=forebay.tuning.Python(threads=4))
    pipe = (
        forebay.Pipeline(_plan(tmp_path), forebay.Python(fn, worker_init=Scale, columns=["x"]))
        .tuned(tuning)
        .to_numpy()
    )
    seen = []
    for step, b in pipe.epoch(0):
        np.testing.assert_array_equal(b["y"], b["row"].astype(np.float32) * 2)
        seen += b["w"].tolist()
    ids = [m[0] for m in made]
    assert len(made) <= 4 and sorted(ids) == list(range(len(made))) and all(m[1] == 4 for m in made)
    # One per thread.
    assert len({m[2] for m in made}) == len(made)
    assert set(seen) <= set(ids)


def test_reseeded_worker_state_draws_per_sample(tmp_path: Path) -> None:
    """A stateful generator reseeded from each sample's draw key (Albumentations' pattern) repeats
    per sample."""

    def make(worker: Worker) -> np.random.Generator:
        return np.random.default_rng(0)

    def fn(sample: dict, g: np.random.Generator) -> dict:
        g.bit_generator.state = np.random.default_rng(
            forebay.random.Random(sample["draw"]).seed()
        ).bit_generator.state
        return {"u": np.float64(g.random())}

    plan = _plan(tmp_path)

    def run(threads: int) -> np.ndarray:
        tuning = forebay.Tuning(python=forebay.tuning.Python(threads=threads))
        pipe = (
            forebay.Pipeline(plan, forebay.Python(fn, worker_init=make, columns=["x"]))
            .tuned(tuning)
            .to_numpy()
        )
        return np.concatenate([b["u"] for _, b in pipe.epoch(0)])

    np.testing.assert_array_equal(run(1), run(4))
