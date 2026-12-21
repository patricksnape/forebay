"""The docs' code examples (docs/snippets/*.py) run as written in one scratch directory, where the
`make_*.py` ones have made the toy data the others read. GPU: FOREBAY_GPU_TESTS=1 and an NVIDIA
GPU."""

import importlib.util
import os
import pathlib
import re
import subprocess
import sys

import pytest

from forebay import _forebay

SNIPPETS = pathlib.Path(__file__).resolve().parents[2] / "docs" / "snippets"

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)


def _snippets():
    # Run order: the data makers (make_*.py) first, then the rest, each alphabetically.
    names = sorted(p.name for p in SNIPPETS.glob("*.py"))
    return [n for n in names if n.startswith("make_")] + [
        n for n in names if not n.startswith("make_")
    ]


def _run(name, cwd):
    return subprocess.run(
        [sys.executable, str(SNIPPETS / name)], cwd=cwd, capture_output=True, text=True, timeout=600
    )


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """The scratch directory, with the toy data the snippets read made first (so any order, or one
    snippet, runs)."""
    d = tmp_path_factory.mktemp("docs")
    for name in _snippets():
        if name.startswith("make_"):
            r = _run(name, d)
            assert r.returncode == 0, f"{name}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return d


#: Snippets that read what another (not a make_*) writes: that one runs first, in the same
#: directory.
NEEDS = {"manifest_read.py": "ingest_shards.py"}


@pytest.mark.parametrize("name", _snippets())
def test_snippet(name, workdir):
    src = (SNIPPETS / name).read_text()
    # (optional libraries: the outputs pages' and the training frameworks' examples)
    for dep in (
        "cupy",
        "jax",
        "flax",
        "lightning",
        "accelerate",
        "transformers",
        "trl",
        "keras",
        "albumentations",
        "zarr",
        "xarray",
        "pandas",
    ):
        # (found, not imported: Keras imported without the snippet's backend imports TensorFlow)
        if (
            re.search(rf"^(import|from) {dep}\b", src, re.M)
            and importlib.util.find_spec(dep) is None
        ):
            pytest.skip(f"{dep} is not installed")
    # (pandas hands its Arrow stream over through pyarrow)
    if re.search(r"^import pandas\b", src, re.M) and importlib.util.find_spec("pyarrow") is None:
        pytest.skip("pyarrow is not installed")
    if name in NEEDS:
        dep = _run(NEEDS[name], workdir)
        assert dep.returncode == 0, f"{NEEDS[name]} (needed by {name}):\n{dep.stderr[-4000:]}"
    r = _run(name, workdir)
    assert r.returncode == 0, f"{name}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
