"""Every top-level `forebay.X` the documentation uses is part of the public API (`__all__`, so `dir()` and editors
list it), or one of its submodules."""

import glob
import os
import re
import types

import forebay

DOCS = os.path.join(os.path.dirname(__file__), "..", "..")


def test_documented_names_are_exported():
    files = (
        glob.glob(os.path.join(DOCS, "docs", "**", "*.md"), recursive=True)
        + glob.glob(os.path.join(DOCS, "docs", "snippets", "*.py"))
        + [os.path.join(DOCS, "AGENTS.md")]
    )
    used = set()
    for f in files:
        with open(f, encoding="utf-8") as fh:
            used |= set(re.findall(r"\bforebay\.([A-Za-z_]\w*)", fh.read()))
    public = set(forebay.__all__) | set(dir(forebay))
    missing = sorted(
        n
        for n in used
        if hasattr(forebay, n)
        and not n.startswith("_")
        and n not in public
        and not isinstance(getattr(forebay, n), types.ModuleType)
    )
    assert not missing, f"documented but not exported: {missing}"


#: What a pipeline reads (`forebay.Pipeline(plan, *sources)`), what one sample is (`Plan(units=)`) and how samples
#: are batched (`Plan(batching=)`).
SOURCES = (
    "Image",
    "Video",
    "ClipAudio",
    "Audio",
    "Tokens",
    "Tensor",
    "Fields",
    "Bytes",
    "Python",
    "Tiles",
)
UNITS = (
    "Rows",
    "Clips",
    "Spans",
    "Boxes",
    "Grid",
    "TokenWindows",
    "Tile",
    "ThreeCrop",
    "CentreCrop",
    "RowOffsets",
    "Anywhere",
    "Foreground",
    "ByClass",
)
BATCHING = ("Buckets", "BucketMetric", "Budget")
#: Names the plan's units and the sources replace: none of them is reachable as `forebay.X`.
GONE = (
    "Segments",
    "UnitTable",
    "Intervals",
    "TimeWindows",
    "ClipUnits",
    "ClipExtra",
    "VideoCrop",
    "Window",
)


def test_sources_units_and_batching_are_exported():
    missing = [n for n in SOURCES + UNITS + BATCHING if n not in forebay.__all__]
    assert not missing, f"not exported: {missing}"
    assert (
        forebay.Clips.__module__ == "forebay.units" and forebay.Budget.__module__ == "forebay.units"
    )


def test_the_replaced_names_are_gone():
    assert not [n for n in GONE if n in forebay.__all__]
    reachable = [n for n in GONE if hasattr(forebay, n)]
    assert not reachable, f"still reachable as forebay.X: {reachable}"


def test_the_documentation_uses_none_of_the_replaced_names():
    files = (
        glob.glob(os.path.join(DOCS, "docs", "**", "*.md"), recursive=True)
        + glob.glob(os.path.join(DOCS, "docs", "snippets", "*.py"))
        + [os.path.join(DOCS, "AGENTS.md")]
    )
    used = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for n in set(re.findall(r"\bforebay\.([A-Za-z_]\w*)", fh.read())) & set(GONE):
                used.setdefault(n, []).append(os.path.relpath(f, DOCS))
    assert not used, f"documented but replaced: {used}"
