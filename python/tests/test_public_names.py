"""Every top-level `forebay.X` the documentation uses is part of the public API (`__all__`, so `dir()` and editors
list it), or one of its submodules."""

import glob
import os
import re
import types

import forebay

DOCS = os.path.join(os.path.dirname(__file__), "..", "..")


def test_documented_names_are_exported():
    files = (glob.glob(os.path.join(DOCS, "docs", "**", "*.md"), recursive=True)
             + glob.glob(os.path.join(DOCS, "docs", "snippets", "*.py")) + [os.path.join(DOCS, "AGENTS.md")])
    used = set()
    for f in files:
        with open(f, encoding="utf-8") as fh:
            used |= set(re.findall(r"\bforebay\.([A-Za-z_]\w*)", fh.read()))
    public = set(forebay.__all__) | set(dir(forebay))
    missing = sorted(n for n in used if hasattr(forebay, n) and not n.startswith("_") and n not in public
                     and not isinstance(getattr(forebay, n), types.ModuleType))
    assert not missing, f"documented but not exported: {missing}"
