"""The README's examples are the docs snippets the suite runs: its copy of each must match the
snippet exactly."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_the_readme_reproducibility_example_is_the_tested_snippet():
    readme = (ROOT / "README.md").read_text()
    snippet = (ROOT / "docs" / "snippets" / "reproduce.py").read_text().rstrip("\n")
    blocks = re.findall(r"```python\n(.*?)\n```", readme, re.S)
    assert snippet in blocks, (
        "README.md's reproducibility example differs from docs/snippets/reproduce.py"
    )
