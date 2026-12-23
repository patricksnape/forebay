"""The zoo's provenance records (zoo/upstream.py).

Each entry names one upstream commit in full and its pages say so."""

import importlib.util
import os
import re

import pytest

ZOO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "zoo")


def _module(name):
    spec = importlib.util.spec_from_file_location(f"zoo_{name}", os.path.join(ZOO, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = _module("upstream")


def test_every_entry_has_a_record():
    assert set(U.ENTRIES) == set(_module("entries").ENTRIES)


@pytest.mark.parametrize("name", sorted(U.ENTRIES))
def test_record(name):
    u = U.ENTRIES[name]
    for repo, sha, links in [(u.repo, u.sha, u.links), *u.also]:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        assert re.fullmatch(r"[0-9a-f]{40}", sha)
        assert links and all(0 < k.first <= k.last and k.text for k in links)
    assert u.release and u.runs and u.defaults
    for page in U.pages(name):
        with open(page) as f:
            assert U.section(name) in f.read(), f"{page}: run python zoo/upstream.py --write"
    with open(os.path.join(ZOO, name, "reference.py")) as f:
        assert u.sha in f.read()
