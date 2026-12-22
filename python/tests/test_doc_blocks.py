"""The Python written directly in the README and the docs pages parses, and every forebay name and
keyword it uses exists. (The suite runs the code that pages include from a snippet.)"""

import ast
import inspect
import pathlib
import re
import textwrap

import forebay
import forebay.lance
import forebay.tools.plan_report
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGES = [
    ROOT / "README.md",
    *(p for p in sorted((ROOT / "docs").rglob("*.md")) if p.name != "changelog.md"),
]
BLOCK = re.compile(r"^( *)```python[^\n]*\n(.*?)^\1```", re.S | re.M)


def _blocks():
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for m in BLOCK.finditer(text):
            if "--8<--" not in m.group(2):
                line = text[: m.start()].count("\n") + 1
                yield pytest.param(textwrap.dedent(m.group(2)), id=f"{page.name}:{line}")


def _resolve(node):
    """The object a `forebay.a.b` expression names, or None for another expression."""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if not (isinstance(node, ast.Name) and node.id == "forebay") or not names:
        return None
    x = forebay
    for n in reversed(names):
        assert hasattr(x, n), f"forebay has no {'.'.join(reversed(names))}"
        x = getattr(x, n)
    return x


@pytest.mark.parametrize("code", list(_blocks()))
def test_inline_code_names_what_exists(code):
    tree = ast.parse(code)
    delivered = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            _resolve(node)
        if not isinstance(node, ast.Call):
            continue
        f = _resolve(node.func)
        if f is forebay.Fields:
            delivered |= {a.value for a in node.args if isinstance(a, ast.Constant)}
        if f is None or not callable(f):
            continue
        try:
            params = inspect.signature(f).parameters
        except (TypeError, ValueError):
            continue
        if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
            unknown = {k.arg for k in node.keywords if k.arg} - set(params)
            assert not unknown, f"{ast.unparse(node.func)} takes no {sorted(unknown)}"
    if "forebay.Pipeline(" in code and "forebay.Image(" in code and 'batch["label"]' in code:
        assert "label" in delivered, 'batch["label"] needs forebay.Fields("label")'
