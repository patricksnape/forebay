"""A script that exits with a pipeline's iterator still open exits cleanly: the iterators are closed
at interpreter exit (their lanes stop and native threads are joined before teardown)."""

import os
import subprocess
import sys
import tempfile

import pytest

from forebay import _forebay
from test_dlpack import _folder

CODE = """
import sys
import forebay as fb
pipe = fb.Pipeline(fb.Plan(fb.Dataset(sys.argv[1]), global_batch_size=8, seed=0), fb.Image())\
.transform(fb.RandomResizedCrop(32), fb.HFlip()){out}
g = pipe.steps()
next(g)
next(g)
print("left open")
"""


def _run(root, out):
    return subprocess.run(
        [sys.executable, "-c", CODE.format(out=out), root],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tempfile.gettempdir(),
    )


def test_open_iterator_at_exit_cpu(tmp_path):
    r = _run(_folder(tmp_path), "")
    assert r.returncode == 0 and "left open" in r.stdout, r.stderr[-2000:]


@pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)
def test_open_iterator_at_exit_gpu(tmp_path):
    pytest.importorskip("torch")
    r = _run(
        _folder(tmp_path),
        '.to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))',
    )
    assert r.returncode == 0 and "left open" in r.stdout, r.stderr[-2000:]
