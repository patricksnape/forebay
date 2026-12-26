"""The README's examples run, and its benchmark table is the docs landing page's."""

import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SNIPPETS = ROOT / "docs" / "snippets"


def _blocks():
    return re.findall(r"```python\n(.*?)\n```", (ROOT / "README.md").read_text("utf-8"), re.S)


def test_the_readme_reproducibility_example_is_the_tested_snippet():
    snippet = (SNIPPETS / "reproduce.py").read_text("utf-8").rstrip("\n")
    assert snippet in _blocks(), (
        "README.md's reproducibility example differs from docs/snippets/reproduce.py"
    )


def test_the_benchmark_table_is_the_landing_pages():
    tables = [
        re.findall(r"^\| Workload \|.*\n(?:\|.*\n)+", (ROOT / page).read_text("utf-8"), re.M)
        for page in ("README.md", "docs/index.md")
    ]
    assert len(tables[0]) == 1
    assert tables[0] == tables[1], "the benchmark tables in README.md and docs/index.md differ"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_the_quickstart_runs(tmp_path, device):
    """The quickstart's blocks in one program: the batch, then the training loop on a device."""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    if device != "cpu" and os.environ.get("FOREBAY_GPU_TESTS") != "1":
        pytest.skip("needs FOREBAY_GPU_TESTS=1")
    first, train, look = _blocks()[:3]
    assert "forebay.index.files" in first and "cross_entropy" in train and "plan.view" in look
    loop = train.replace("cuda:0", device)
    assert loop.count(device) == 1
    model = f"""
import torch
model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(4)).to("{device}")
"""
    made = subprocess.run(
        [sys.executable, str(SNIPPETS / "make_toy_images.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert made.returncode == 0, made.stderr[-2000:]
    program = "\n".join([first, model, loop, look])
    r = subprocess.run(
        [sys.executable, "-c", program], cwd=tmp_path, capture_output=True, text=True, timeout=300
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert "(64, 3, 224, 224)" in r.stdout
