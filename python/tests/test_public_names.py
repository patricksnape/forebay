"""Every top-level `forebay.X` the documentation uses is part of the public API (`__all__`, so
`dir()` and editors list it), or one of its submodules."""

import glob
import inspect
import os
import pathlib
import pickle
import re
import subprocess
import sys
import types

import pytest

import forebay

DOCS = os.path.join(os.path.dirname(__file__), "..", "..")


def test_import_forebay_reaches_every_submodule():
    """`forebay.errors.CheckFailed` works after `import forebay` alone, in a new process."""
    refs = set()
    for f in glob.glob(os.path.join(DOCS, "docs", "**", "*.md"), recursive=True):
        with open(f, encoding="utf-8") as fh:
            refs |= set(re.findall(r"\]\[forebay\.([a-z_]+)\.\w+\]", fh.read()))
    # (`capabilities` is the function of that name)
    refs = sorted(m for m in refs - {"capabilities"} if not m.startswith("_"))
    assert "check" in refs
    code = (
        "import forebay, types\n"
        "missing = [n for n in dir(forebay) if not hasattr(forebay, n)]\n"
        f"missing += [m for m in {refs} if not hasattr(forebay, m)]\n"
        "assert not missing, missing\n"
        "assert issubclass(forebay.errors.CheckFailed, Exception)\n"
        "assert not hasattr(forebay, 'nonsense')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_dir_lists_the_submodules_and_the_public_names():
    listed = [n for n in dir(forebay) if n not in forebay.__all__]
    assert "types" in listed and "random" in listed
    unlisted = {
        "check",
        "heatmap",
        "host",
        "mixup",
        "mosaic",
        "python_stage",
        "randaugment",
        "sources",
    }
    assert not unlisted & set(listed)


def test_specialist_names_have_one_home():
    """The top level holds datasets, plans, pipelines and what they take, and no more."""
    homes = {
        "kernel": ("Kernel", "In", "Out"),
        "options": ("Placement", "CacheStore", "BlobFilter"),
        "types": ("Capabilities", "Gpu", "PipelineStats", "ResumeState", "Rule"),
    }
    for module, names in homes.items():
        for name in names:
            assert hasattr(getattr(forebay, module), name), name
            assert not hasattr(forebay, name) and name not in forebay.__all__, name


def test_every_option_is_in_options_all():
    from forebay import options

    here = {
        n
        for n, v in vars(options).items()
        if inspect.isclass(v) and v.__module__ == options.__name__ and not n.startswith("_")
    }
    # (Crop is no argument of any API)
    assert here - {"Crop"} == set(options.__all__)


def test_transforms_take_one_unnamed_argument():
    """`RandomResizedCrop(64, 64)` is a mistake, not a scale; `Normalize(mean, std)` is clear."""
    with pytest.raises(TypeError):
        forebay.RandomResizedCrop(64, 64)
    with pytest.raises(TypeError, match="num_classes"):
        forebay.Mixup()
    assert forebay.Normalize((0.5,) * 3, (0.2,) * 3).std == (0.2,) * 3
    assert forebay.ColorJitter(0.4, 0.3, 0.2, 0.1).hue == 0.1


def test_pipeline_signature_and_repr(tmp_path):
    assert list(inspect.signature(forebay.Pipeline).parameters) == ["plan", "sources"]
    ds = forebay.index.table(str(tmp_path), {"x": [1, 2]}).dataset
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=2), forebay.Fields("x"))
    assert repr(pipe).startswith(f"forebay.Pipeline(Dataset({ds.dataset_dir!r}), ")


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


#: What a pipeline reads (`forebay.Pipeline(plan, *sources)`), what one sample is (`Plan(units=)`)
#: and how samples are batched (`Plan(batching=)`).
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
)
UNITS = (
    "Rows",
    "Clips",
    "Spans",
    "Patches",
    "Grid",
    "TokenWindows",
    "Tile",
    "ThreeViews",
    "CenterView",
    "RowOffsets",
    "Anywhere",
    "Foreground",
    "ByClass",
)
BATCHING = ("Buckets", "BucketMetric", "Budget")
#: Names the plan's units and the sources replace: none of them is reachable as `forebay.X`.
GONE = (
    "CentreCrop",
    "ThreeCrop",
    "Crop",
    "Segments",
    "UnitTable",
    "Intervals",
    "TimeWindows",
    "ClipUnits",
    "ClipExtra",
    "VideoCrop",
    "Align",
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


def test_every_exception_lives_in_errors():
    """One home: no other public module defines or passes on an exception class."""
    found = []
    for m in dir(forebay):
        mod = getattr(forebay, m)
        if isinstance(mod, types.ModuleType) and m != "errors":
            found += [
                f"{m}.{n}"
                for n, x in vars(mod).items()
                if isinstance(x, type) and issubclass(x, Exception)
            ]
    assert not found, found
    names = [n for n, x in vars(forebay.errors).items() if isinstance(x, type)]
    errors = [n for n in names if issubclass(getattr(forebay.errors, n), Exception)]
    assert {"CheckFailed", "VerifyFailed", "OverBudget", "KernelNotCached"} < set(errors)
    assert all(issubclass(getattr(forebay.errors, n), RuntimeError) for n in errors)


def test_a_failed_check_pickles_with_its_report():
    from forebay.check import CheckReport, Issue

    report = CheckReport([Issue(forebay.options.Severity.ERROR, "title", "detail", "fix")])
    e = pickle.loads(pickle.dumps(forebay.errors.CheckFailed(report)))
    assert e.report == report and "title" in str(e)


def test_public_names_have_us_spelling():
    """The names, arguments, fields and enum values of the public modules."""
    british = re.compile(r"centre|colour|grey|neighbour|normalis|behaviour|licence", re.I)
    names = set(forebay.__all__)
    for m in dir(forebay):
        mod = getattr(forebay, m)
        for owner in vars(mod).values() if isinstance(mod, types.ModuleType) else (mod,):
            if not getattr(owner, "__module__", "").startswith("forebay") or not callable(owner):
                continue
            names.add(getattr(owner, "__name__", m))
            members = vars(owner) if isinstance(owner, type) else {}
            names |= set(getattr(owner, "__annotations__", {})) | set(members)
            names |= {
                str(getattr(v, "value", "")) for v in getattr(owner, "__members__", {}).values()
            }
            for f in (owner, *members.values()):
                if inspect.isfunction(f):
                    names |= set(inspect.signature(f).parameters)
    names |= {v.value for v in forebay.keys.PatchKey}
    assert not {n for n in names if british.search(n) and not n.startswith("_")}


def test_what_python_code_imports_is_not_in_a_tools_package():
    root = os.path.dirname(forebay.__file__)
    assert not os.path.exists(os.path.join(root, "tools"))
    texts = glob.glob(os.path.join(DOCS, "docs", "**", "*.md"), recursive=True)
    texts += glob.glob(os.path.join(DOCS, "docs", "snippets", "*.py"))
    texts += glob.glob(os.path.join(DOCS, "plugins", "**", "*.md"), recursive=True)
    texts += [os.path.join(DOCS, "README.md"), os.path.join(DOCS, "AGENTS.md")]
    texts += glob.glob(os.path.join(root, "**", "*.py"), recursive=True)
    bad = [
        os.path.relpath(p, DOCS)
        for p in texts
        if os.path.basename(p) != "changelog.md"
        and re.search(r"forebay[./]tools\b", pathlib.Path(p).read_text(encoding="utf-8"))
    ]
    assert not bad
    for m in forebay._SUBMODULES:
        for name, v in vars(getattr(forebay, m)).items():
            if not name.startswith("_") and callable(v) and hasattr(v, "__qualname__"):
                module = str(getattr(v, "__module__", ""))
                if module.startswith("forebay."):
                    assert getattr(sys.modules[module], v.__qualname__.split(".")[0], None), name


def test_index_leaves_the_data_in_place_and_ingest_writes_it():
    for name in ("tokenize", "from_loader", "Chat", "Preference"):
        assert name in forebay.ingest.__all__ and not hasattr(forebay.index, name)


def _public(module, seen):
    """Every public object reachable from `module` through forebay's public names."""
    for name in (n for n in dir(module) if n[0] != "_"):
        obj = getattr(module, name, None)
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        where = getattr(obj, "__module__", None) or getattr(obj, "__name__", None)
        if isinstance(where, str) and where.startswith("forebay"):
            yield name, where
            if isinstance(obj, type(forebay)):
                yield from _public(obj, seen)


def test_no_public_name_or_page_is_in_the_tools_package():
    found = dict(_public(forebay, set()))
    assert len(found) > 150 and "tokenize" in found
    assert not {n: m for n, m in found.items() if ".tools" in m or "._cli" in m}
    repo = pathlib.Path(__file__).parents[2]
    if not (repo / "docs").is_dir():
        pytest.skip("needs the repository")
    pages = [p for d in ("docs", "plugins", "zoo", "ci") for p in (repo / d).rglob("*.*")]
    pages += [repo / "README.md", repo / "AGENTS.md"]
    old = re.compile(r"forebay\.tools|python -m forebay\.|aot --baseline")
    text = {p: p.read_text(errors="ignore") for p in pages if p.is_file()}
    assert not [str(p) for p, t in text.items() if old.search(t)]
