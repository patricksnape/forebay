"""The audio lane decodes the common containers (WAV, FLAC, MP3, Ogg Vorbis / Opus, M4A) and takes an integer
`duration` column. Needs ffmpeg; the lane runs on the CPU."""
import os
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

import forebay as fb  # noqa: E402
from forebay.tools.index_files import File, index_table  # noqa: E402

FORMATS = [("wav", "pcm_s16le"), ("flac", "flac"), ("mp3", "libmp3lame"), ("ogg", "libvorbis"),
           ("opus", "libopus"), ("m4a", "aac")]


@pytest.mark.parametrize("ext,codec", FORMATS)
def test_audio_lane_decodes(tmp_path, ext, codec):
    paths = []
    for i in range(4):
        p = str(tmp_path / f"{i}.{ext}")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency={300 + 100 * i}:duration=1",
                        "-ar", "48000", "-c:a", codec, p], check=True)
        paths.append(p)
    index_table(str(tmp_path / "ds"), {"audio": paths, "label": [0, 1, 2, 3], "duration": [1, 1, 1, 1]},
                files={"audio": File()})
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path / "ds")), batch=4, seed=0)).audio(rate=16000, seconds=0.5)
    it = iter(pipe.to_numpy(0, threads=2) if fb._forebay.HAS_CUDA else pipe)
    _, b = next(it)
    it.close()
    a = np.asarray(b["audio"])
    assert b["failures"] == 0 and a.shape[-1] == 8000 and np.abs(a).max() > 0.1
