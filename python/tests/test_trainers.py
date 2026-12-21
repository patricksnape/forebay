"""The training-framework examples (docs/snippets/trainer_*.py, docs/guides/trainers.md) in their several-process
form, on CPU processes so no GPU is needed: each rank's share of every global batch is its own (forebay shards,
not the framework), and a run resumed from a checkpoint trains on the same rows as the uninterrupted one. Each
framework is skipped when it is not installed (they are not forebay dependencies). The docs snippet tests run
the single-process form."""

import importlib.util
import os
import pathlib
import re
import subprocess
import sys

import pytest

SNIPPETS = pathlib.Path(__file__).resolve().parents[2] / "docs" / "snippets"


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """A scratch directory with the docs' toy images (data/images/<class>/*.jpg)."""
    d = tmp_path_factory.mktemp("trainers")
    _run([str(SNIPPETS / "make_toy_images.py")], d)
    return d


def _run(argv: list[str], cwd: pathlib.Path, launcher: list[str] | None = None) -> str:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # (CPU processes: the examples' --cpu form)
    r = subprocess.run(
        [*(launcher or [sys.executable]), *argv],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )
    assert r.returncode == 0, f"{argv}:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
    return r.stdout


def _needs(*modules: str) -> None:
    for m in modules:
        if importlib.util.find_spec(m) is None:
            pytest.skip(f"{m} is not installed")


TORCHRUN = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2"]


def _resumed_same(out: str, ranks: int) -> bool:
    # (by match, not by line: torchrun can write two ranks' lines with no newline between them)
    verdicts = re.findall(r"same rows[^:\n]*: (True|False)", out)
    return len(verdicts) == ranks and all(v == "True" for v in verdicts)


def _disjoint(out: str, ranks: int) -> bool:
    return f"world size {ranks}: no row is in two ranks' shares of a step: True" in out


def test_lightning_two_ranks(workdir):
    _needs("lightning")
    out = _run([str(SNIPPETS / "trainer_lightning.py"), "--devices", "2", "--cpu"], workdir)
    assert _disjoint(out, 2) and _resumed_same(out, 2) and out.count("batches of 16") == 2, out


def test_fabric_two_ranks(workdir):
    _needs("lightning")
    out = _run([str(SNIPPETS / "trainer_fabric.py"), "--devices", "2", "--cpu"], workdir)
    assert _disjoint(out, 2) and _resumed_same(out, 2) and out.count("batches of 16") == 2, out


def test_accelerate_two_processes(workdir):
    _needs("accelerate")
    s = str(SNIPPETS / "trainer_accelerate.py")
    first = _run([s, "--cpu"], workdir, TORCHRUN)
    assert _disjoint(first, 2) and first.count("batches of 16") == 2, first
    again = _run([s, "--cpu", "--resume", "ckpt-accelerate/step5"], workdir, TORCHRUN)
    assert _resumed_same(again, 2), again


def test_transformers_trainer(workdir):
    _needs("transformers", "accelerate")
    s = str(SNIPPETS / "trainer_transformers.py")
    first = _run([s, "--cpu"], workdir, TORCHRUN)
    assert _disjoint(first, 2) and first.count("batches of 16") == 2, first
    # Resumed in one process: the Trainer's own optimizer state, saved by CPU processes on the device "cpu:0",
    # does not load back in several (torch.load has no "cpu:0" location), which is the Trainer's, not forebay's.
    _run([s, "--cpu"], workdir)
    again = _run([s, "--cpu", "--resume", "ckpt-hf/checkpoint-5"], workdir)
    assert _resumed_same(again, 1), again


def test_keras(workdir):
    _needs("keras")
    out = _run([str(SNIPPETS / "trainer_keras.py")], workdir)
    assert _resumed_same(out, 1) and "21 batches of 32" in out, out


def test_jax_two_processes(workdir):
    _needs("jax", "flax", "optax")
    s = str(SNIPPETS / "trainer_jax.py")
    procs = [
        subprocess.Popen(
            [sys.executable, s, "--cpu", "--processes", "2", "--process-id", str(i)],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        for i in (1, 0)
    ]
    outs = [p.communicate(timeout=900) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e[-4000:] for _, e in outs]
    out = "".join(o for o, _ in outs)
    assert _disjoint(out, 2) and _resumed_same(out, 2), out
