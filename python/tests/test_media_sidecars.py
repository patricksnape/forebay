"""Video media indexes (DATASET/_forebay_media) are named by content: a later index build of the same dataset
(other videos, or the same in another order) never changes the files an earlier manifest version names."""

import os
import shutil
import subprocess

import pytest

import forebay


def _video(path, seconds):
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=duration={seconds}:size=64x48:rate=8",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def _sidecars(ds):
    d = os.path.join(ds, "_forebay_media")
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}


def test_a_second_index_build_keeps_the_first_manifest_s_indexes(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _video(a, 2)
    _video(b, 5)
    ds = str(tmp_path / "ds")
    forebay.index.table(
        ds,
        {"media": [str(a), str(b)], "label": [0, 1]},
        file_columns={"media": forebay.index.File()},
    )
    first = _sidecars(ds)
    assert len(first) == 2
    forebay.index.table(
        ds,
        {"media": [str(b), str(a)], "label": [1, 0]},
        file_columns={"media": forebay.index.File()},
    )
    # (the first version's files, unchanged; the reordered build found the same indexes under the same names)
    assert _sidecars(ds) == first
