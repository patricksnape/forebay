"""The docs' code examples (docs/snippets/*.py) run as written, in order, in one scratch directory (the
`make_*.py` ones make the toy data the others read). GPU: FOREBAY_GPU_TESTS=1 and an NVIDIA GPU."""
import os
import pathlib
import subprocess
import sys

import pytest

from forebay import _forebay

SNIPPETS = pathlib.Path(__file__).resolve().parents[2] / "docs" / "snippets"

pytestmark = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
                                reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)")


def _snippets():
    # Run order: the data makers (make_*.py) first, then the rest, each alphabetically.
    names = sorted(p.name for p in SNIPPETS.glob("*.py"))
    return [n for n in names if n.startswith("make_")] + [n for n in names if not n.startswith("make_")]


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("docs")


@pytest.mark.parametrize("name", _snippets())
def test_snippet(name, workdir):
    src = (SNIPPETS / name).read_text()
    for dep in ("cupy", "jax"):
        if f"import {dep}" in src:
            pytest.importorskip(dep)
    r = subprocess.run([sys.executable, str(SNIPPETS / name)], cwd=workdir, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, f"{name}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
