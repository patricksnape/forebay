"""Regenerate the skills' reference files that are extracted from the documentation.

    python plugins/forebay/build_references.py           # rewrite them
    python plugins/forebay/build_references.py --check   # exit 1 if they differ from what the docs give

`convert-loader/reference/mapping.md` comes from docs/guides/migrate-pytorch.md, and
`optimize-loader/reference/levers.md` from docs/concepts/performance.md: their tables and sections, with the
site's relative links made absolute and snippet includes dropped. Edit the docs, then run this; never edit the two
files by hand.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKILLS = Path(__file__).resolve().parent / "skills"
BASE = "https://forebay.readthedocs.io/en/latest/"


def _links(text: str, page: str) -> str:
    """`page` is the source page's path under docs/ without .md (for example guides/migrate-pytorch)."""
    here = page.rsplit("/", 1)[0] + "/"
    text = re.sub(r"\[([^\]]+)\]\[forebay\.[^\]]+\]", r"\1", text)  # (API autorefs: the name alone)

    def rel(m: re.Match[str]) -> str:
        label, path = m.group(1), m.group(2)
        if path.startswith(("http://", "https://")):
            return m.group(0)
        anchor = ""
        if "#" in path:
            path, anchor = path.split("#", 1)
            anchor = "#" + anchor
        if not path:
            return f"[{label}]({BASE}{page}/{anchor})"
        path = path[3:] if path.startswith("../") else here + path
        path = path[:-3]
        path = path[: -len("index")] if path.endswith("/index") else path + "/"
        return f"[{label}]({BASE}{path}{anchor})"

    return re.sub(r"\[([^\]]+)\]\(([^)]*)\)", rel, text)


def _section(src: str, title: str, cut: str | None = None) -> str:
    i = src.index(title)
    j = src.find("\n## ", i + 1)
    s = src[i: j if j > 0 else None]
    if cut and cut in s:
        s = s[: s.index(cut)]
    return s.rstrip()


def mapping() -> str:
    page = "guides/migrate-pytorch"
    src = (REPO / "docs" / f"{page}.md").read_text()
    parts = [_section(src, "## DataLoader arguments"), _section(src, "## Dataset and `__getitem__`", "```python"),
             _section(src, "## Samplers, shuffling, epochs", "```python"), _section(src, "## Transforms"),
             _section(src, "## What has no forebay equivalent")]
    head = (f"# Mapping an existing loader to forebay\n\nExtracted from the PyTorch migration guide ({BASE}{page}/) by "
            "`build_references.py`, which the online page keeps current; that page also runs both versions on toy "
            "data. `help(...)` on the installed package gives exact signatures.\n\nThe data-in calls are "
            "`forebay.index.files` / `.table` / `.shards` / `.tfrecord` / `.lines` (the tables call them "
            "`index_files`, `index_table` and so on, after their command-line tools).\n\n")
    return head + _links("\n\n".join(parts), page) + "\n"


def levers() -> str:
    page = "concepts/performance"
    src = (REPO / "docs" / f"{page}.md").read_text()
    body = src[src.index("## What is slow"):]
    body = re.sub(r"```(?:python|text)\n--8<-- \"[^\"]+\"\n```\n?", "", body)  # (snippet includes)
    head = (f"# Levers, by symptom and by setup\n\nExtracted from \"Choosing settings\" ({BASE}{page}/) by "
            "`build_references.py`; the online page is the current version. Every number names its machine. Use "
            "`help(...)` on the installed package for exact signatures.\n\n")
    return head + _links(body, page).rstrip() + "\n"


def main(argv: list[str]) -> int:
    out = {SKILLS / "convert-loader/reference/mapping.md": mapping(),
           SKILLS / "optimize-loader/reference/levers.md": levers()}
    stale = [p for p, text in out.items() if not p.exists() or p.read_text() != text]
    if "--check" in argv:
        for p in stale:
            print(f"{p.relative_to(REPO)} is out of date with the docs: run {Path(__file__).relative_to(REPO)}")
        return 1 if stale else 0
    for p, text in out.items():
        p.write_text(text)
    print(f"wrote {len(out)} files ({len(stale)} changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
