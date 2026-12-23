"""Regenerate the skills' reference files that are extracted from the documentation.

    python plugins/forebay/build_references.py           # rewrite them
    python plugins/forebay/build_references.py --check   # exit 1 if they differ from what the docs give

`convert-loader/reference/mapping.md` comes from docs/guides/migrate-pytorch.md, and
`optimize-loader/reference/levers.md` from docs/concepts/performance.md: their tables and sections, with the
site's relative links made absolute and snippet includes dropped. `integrate-trainer/reference/frameworks.md` and
`training-loop.md` come from docs/guides/trainers.md and docs/examples/train.md, with each included snippet written
out in full: they are the tested examples the skill points to. Edit the docs or the snippets, then run this; never
edit these files by hand.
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


def _inline(text: str) -> str:
    """Write out each `--8<--` snippet include (a path under docs/) as the snippet's code."""
    def code(m: re.Match[str]) -> str:
        path, _, section = m.group(2).partition(":")
        source = (REPO / "docs" / path).read_text()
        if section:
            start = f"# --8<-- [start:{section}]\n"
            end = f"# --8<-- [end:{section}]"
            i = source.index(start) + len(start)
            source = source[i:source.index(end, i)]
        source = re.sub(r"^ *# --8<-- \[(?:start|end):\w+\]\n", "", source, flags=re.MULTILINE)
        return m.group(1) + source.rstrip() + "\n```"

    return re.sub(r"(```python\n)--8<-- \"([^\"]+)\"\n```", code, text)


def mapping() -> str:
    page = "guides/migrate-pytorch"
    src = (REPO / "docs" / f"{page}.md").read_text()
    parts = [_section(src, "## Where to start, and when to stop", "### Does a conversion"),
             _section(src, "## DataLoader arguments"), _section(src, "## Dataset and `__getitem__`", "```python"),
             _section(src, "## Samplers, shuffling, epochs", "```python"), _section(src, "## Transforms"),
             _section(src, "## What has no Forebay equivalent")]
    head = (f"# Mapping an existing loader to forebay\n\nExtracted from the PyTorch migration guide ({BASE}{page}/) by "
            "`build_references.py`, which the online page keeps current; that page also runs both versions on toy "
            "data. `help(...)` on the installed package gives exact signatures.\n\nThe data-in calls are "
            "`forebay.index.files` / `.table` / `.shards` / `.tfrecord` / `.lines`, and "
            "`forebay.ingest.from_loader` for a one-time conversion.\n\n")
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


def frameworks() -> str:
    page = "guides/trainers"
    src = (REPO / "docs" / f"{page}.md").read_text()
    body = src[src.index("## What every framework needs"):]
    head = (f"# Training frameworks: the tested examples\n\nExtracted from \"Training frameworks\" ({BASE}{page}/) by "
            "`build_references.py`, with each example script written out in full (in forebay's repository: "
            "`docs/snippets/trainer_*.py`, run by the docs' tests and `python/tests/test_trainers.py`). The online "
            "page is the current version. Each image script trains on the docs' toy images and checks two things: no "
            "row is in two ranks' shares of a step, and a resumed run trains on the rows of the uninterrupted one. "
            "Each causal language model script checks the weights it trains against a plain loop with an explicit "
            "cross-entropy of the same targets. Use `help(...)` on the installed package for exact signatures.\n\n")
    return head + _inline(_links(body, page)).rstrip() + "\n"


def training_loop() -> str:
    page = "examples/train"
    src = (REPO / "docs" / f"{page}.md").read_text()
    body = src[src.index("\n") + 1:].lstrip()
    head = (f"# A plain PyTorch loop, and the same loop under torchrun\n\nExtracted from \"A complete training loop\" "
            f"({BASE}{page}/) by `build_references.py`, with the example script written out in full (in forebay's "
            "repository: `docs/snippets/train_loop.py`, run by the test suite; the DDP section is not run). The online "
            "page is the current version.\n\n")
    return head + _inline(_links(body, page)).rstrip() + "\n"


def main(argv: list[str]) -> int:
    out = {SKILLS / "convert-loader/reference/mapping.md": mapping(),
           SKILLS / "optimize-loader/reference/levers.md": levers(),
           SKILLS / "integrate-trainer/reference/frameworks.md": frameworks(),
           SKILLS / "integrate-trainer/reference/training-loop.md": training_loop()}
    stale = [p for p, text in out.items() if not p.exists() or p.read_text() != text]
    if "--check" in argv:
        for p in stale:
            print(f"{p.relative_to(REPO)} is out of date with the docs: run {Path(__file__).relative_to(REPO)}")
        return 1 if stale else 0
    for p, text in out.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(f"wrote {len(out)} files ({len(stale)} changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
