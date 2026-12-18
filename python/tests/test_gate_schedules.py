"""bench/gate/schedules.py: a captured schedule, its resume and the comparison of two captures."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

GATE = Path(__file__).resolve().parents[2] / "bench" / "gate"


@pytest.fixture(scope="module")
def schedules() -> Any:
    spec = importlib.util.spec_from_file_location("gate_schedules", GATE / "schedules.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gate_schedules"] = mod
    spec.loader.exec_module(mod)
    return mod


def _capture(schedules: Any, name: str, root: Path) -> list[dict[str, Any]]:
    out = root / f"{name}.jsonl"
    with out.open("w") as f:
        for ln in schedules.capture_case(name, schedules.Paths(fixtures=root / "data")):
            f.write(json.dumps(ln) + "\n")
    lines: list[dict[str, Any]] = schedules.read_case(out)
    return lines


def test_packed_training_epochs_draw_from_the_next_source_epoch(schedules: Any, tmp_path: Path) -> None:
    lines = _capture(schedules, "probe-packed-seed1", tmp_path)
    assert lines[0]["header"]["epoch_bounds"] == {"0": [0, 3], "1": [3, 6], "2": [6, 9]}
    steps = [ln for ln in lines if ln.get("phase") == "epoch1"]
    assert [ln["entries"]["source_epoch"]["values"] for ln in steps] == [[1], [1], [2]]
    assert lines[-1]["footer"]["resume"]["agrees"]
    assert lines[-1]["footer"]["preview_agrees"]


def test_one_rank_resumes_onto_two_with_the_same_pixels(schedules: Any, tmp_path: Path) -> None:
    lines = _capture(schedules, "probe-resume-ranks", tmp_path)
    resumed = [ln for ln in lines if ln.get("phase") == "resume-2-ranks"]
    straight = {ln["step"]: ln for ln in lines if ln.get("phase") == "epoch0"}
    assert [ln["step"] for ln in resumed] == [2, 3]
    for ln in resumed:
        image = ln["entries"]["image"]
        assert not image["exact"] and "stats" in image
        assert image["digest"] == straight[ln["step"]]["entries"]["image"]["digest"]
        assert ln["entries"]["row"]["values"] == straight[ln["step"]]["entries"]["row"]["values"]
    assert lines[-1]["footer"]["resume"] == {"at": 2, "steps": 2, "ranks": 2, "agrees": True}


def test_compare_finds_a_changed_row_and_tolerates_moved_pixels(schedules: Any, tmp_path: Path,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    lines = _capture(schedules, "probe-resume-ranks", old)
    schedules.digest_dir(old)

    def write(edit: Any) -> int:
        new.mkdir(exist_ok=True)
        changed = json.loads(json.dumps(lines))
        edit(changed[1]["entries"])
        with (new / "probe-resume-ranks.jsonl").open("w") as f:
            f.writelines(json.dumps(ln) + "\n" for ln in changed)
        schedules.digest_dir(new)
        status: int = schedules.compare(old, new, 0.01, 0.5)
        return status

    def pixels(e: dict[str, Any]) -> None:  # (a decoded value moved within the tolerance)
        e["image"]["digest"] = "0" * 24
        e["image"]["stats"]["mean"] += 0.1

    assert write(pixels) == 0
    assert json.loads((old / "digest.json").read_text())["schedule"] == json.loads(
        (new / "digest.json").read_text())["schedule"]

    def row(e: dict[str, Any]) -> None:
        e["row"]["values"][0] += 1
        e["row"]["digest"] = "1" * 24

    assert write(row) == 1
    assert "row differs (first at flat index 0" in capsys.readouterr().out


def test_describe_keeps_small_integers_and_summarises_floats(schedules: Any) -> None:
    ids = schedules.describe("row", np.arange(5, dtype=np.int64))
    assert ids["exact"] and ids["values"] == [0, 1, 2, 3, 4]
    x = schedules.describe("latent", np.full((2, 3), 0.5, np.float16))
    assert not x["exact"] and x["stats"]["mean"] == 0.5 and x["shape"] == [2, 3]
    assert schedules.describe("failures", 2)["value"] == 2
