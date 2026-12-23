"""Smoke test of an installed release wheel on a machine without a GPU, torch or JAX (CI runners).

    python ci/release/smoke.py      # run from outside the repository (so the source tree does not shadow it)

Imports forebay (with torch and JAX unimportable), checks the build flavour for the platform, indexes a few
files and plans a pipeline (plan view: no GPU needed); iterates it too where a GPU is present. Writes a Lance
dataset with a blob column and builds its manifest. Opens a FLAC file, a WAV file and an MPEG-TS video from memory, which need
the bundled FFmpeg's demuxers (forebay.writer.Audio opens the FLAC files that it writes this way). Runs the installed
`forebay` command."""
from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import wave
import zlib

sys.modules["torch"] = None  # type: ignore[assignment]  # (NumPy is the only mandatory dependency)
sys.modules["jax"] = None  # type: ignore[assignment]

import numpy as np  # noqa: E402

import forebay  # noqa: E402
from forebay import _forebay  # noqa: E402

cuda_platform = sys.platform.startswith("linux") or sys.platform == "win32"
print("forebay", forebay.__version__, "on", sys.platform, "(NVIDIA platform)" if _forebay.HAS_CUDA else "(no NVIDIA driver)")
assert not (sysconfig.get_config_var("Py_GIL_DISABLED") and sys._is_gil_enabled()), "importing forebay enabled the GIL"
assert _forebay.HAS_CUDA == cuda_platform, "Linux and Windows drive NVIDIA GPUs; macOS has no NVIDIA driver"

with tempfile.TemporaryDirectory() as d:
    rows = []
    for i in range(32):
        p = os.path.join(d, f"{i}.bin")
        with open(p, "wb") as f:
            f.write(bytes([i]) * 16)
        rows.append({"blob": p, "label": i % 4})
    forebay.index.table(os.path.join(d, "ds"), rows, file_columns={"blob": forebay.index.File()})
    base = forebay.Pipeline(forebay.Plan(forebay.Dataset(os.path.join(d, "ds")), global_batch_size=8, seed=0, shuffle=forebay.Runs(4)),
                            forebay.Python(lambda s: {"v": np.frombuffer(s["blob"], np.uint8)[:1].copy()}, columns=["blob"])
                            ).tuned(forebay.Tuning(python=forebay.tuning.Python(threads=2)))
    pipe = base.to_numpy(0)
    view = pipe.view(steps=4)
    assert len(view.sql("SELECT * FROM samples")) == 32
    try:
        gpu = _forebay.HAS_CUDA and _forebay.cuda_driver_present() and _forebay.cuda_synchronize(0) is None
    except RuntimeError:  # (a driver but no device)
        gpu = False
    if _forebay.HAS_CUDA and not _forebay.cuda_driver_present():
        # Without a driver a GPU lane fails with a clear error (not a crash or a panic).
        try:
            next(iter(forebay.Pipeline(forebay.Plan(forebay.Dataset(os.path.join(d, "ds")), global_batch_size=8),
                                       forebay.Image("blob")).transform(forebay.Resize(32), forebay.CenterCrop(32)).to_numpy(0)))
        except RuntimeError as e:
            assert "no NVIDIA driver found" in str(e), e
        else:
            raise AssertionError("a GPU lane ran without a driver")
    # On the GPU where there is one, else on the CPU (every wheel has the engine).
    it = iter(pipe if gpu else base.to_numpy())
    for step, b in it:
        assert sorted(int(v[0]) for v in b["v"]) == sorted(int(r) for r in b["row"])
        if step == 3:
            break
    it.close()
with tempfile.TemporaryDirectory() as d:
    uri = os.path.join(d, "ds")
    schema = {"id": np.int64, "image": forebay.writer.Blob(), "label": np.int32, "caption": str,
              "kf": forebay.writer.List(np.float32)}
    with forebay.writer.Writer(uri, schema) as w:
        w.write({"id": [0, 1, 2], "image": [b"a" * 10, b"b" * 20, b""], "label": [1, 2, 3],
                 "caption": ["x", None, "z"], "kf": [[0.0, 1.5], None, []]})
    assert forebay.Dataset(uri).sql("SELECT COUNT(*) AS n FROM labels") == [{"n": 3}]
    written_view = forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), global_batch_size=3, seed=0),
                                    forebay.Python(lambda s: {"n": np.frombuffer(s["image"], np.uint8)[:0].copy()},
                                                   columns=["image"])
                                    ).to_numpy(0, tuning=forebay.Tuning(python=forebay.tuning.Python(threads=1))).view(steps=1)
    assert len(written_view.sql("SELECT * FROM samples")) == 3
# 0.1 s of a 440 Hz tone at 8 kHz, and one 16x16 MPEG-4 frame (zlib).
FLAC = (
    "ZkxhQ4AAACIDIAMgAAFZAAFZAfQA8AAAAyAQwjlZxu/PiF5P0MPupVbl//h0CAADH/dOAAAFawoyDcUPtg/NDgUKlOYt4qRuQcfXYJU+0GHN"
    "fmWAAXcoEQkCIByUiESFgYZCnvhQwk5ECJcKQwoByRLM4SYFJoVCIaEkJMIgWIEEnDAoGhIlNDJISSUKXJgRAwkoaUIJOBhMyXIhyFCFApC7"
    "lAiEgRAOSkQiQsDDIU98KGEnIgRLhSGFAOSJZnCTApNCoRDQkhJhECxAgk4YFA0JEpoZJCSShS5MCIGElDShBJwMJmS5EOQoQoFIXcoEQkCI"
    "ByUiESFgYZCnvhQwk5ECJcKQwoByRLM4SYFJoVCIaEkJMIgWIEEnDAoGhIlNDJISSUKXJgRAwkoaUIJOBhMyXIhyFCFApC7lAiEgRAOSkQiQ"
    "sDDIU98KGEnIgRLhSGFAOSJZnCTApNCoRDQkhJhECxAgk4YFA0JEpoZJCSShS5MCIGElDShBJwMJmS5EOd9/"
)
MPEG_TS = (
    "eNpzdxAUYHD6oMrAeJCB4T/jfwbGPw0iHkKMbG5uuQWp6ZzBqUVlmcmpBoblNc6n/g8u4O7AIMDAsIEX7HYGxg8MWhtZNv0fGsA9AOh2pg1C"
    "YLc/ZPjAIAAi+p0fHR8CbndkMMgMYGCo5qljoL1twJh9wMDQ0MCqyMB+IxHI28AIJLZ2CgNJULQrMBzp7WDQZWhhEkkGcjf5JJYlmxnrGeoZ"
    "GhgB+ZsZBNiB1DbBRjeOb/f3AwBwP2aX"
)
info = _forebay.ingest_bytes(base64.b64decode(FLAC))[1]
assert (info["format"], info["audio_codec"], info["audio_rate"]) == ("flac", "flac", 8000), info
with io.BytesIO() as f:
    with wave.open(f, "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes(1600))
    info = _forebay.ingest_bytes(f.getvalue())[1]
assert (info["format"], info["audio_codec"], info["audio_rate"]) == ("wav", "pcm_s16le", 8000), info
try:
    _forebay.ingest_bytes(zlib.decompress(base64.b64decode(MPEG_TS)))
except RuntimeError as e:
    assert "rewrite it as MP4" in str(e), e  # (recognised, with what to do)
else:
    raise AssertionError("an MPEG-TS video was taken, whose packets are not whole in the file")
command = shutil.which("forebay", path=sysconfig.get_path("scripts"))
assert command is not None, f"no forebay command in {sysconfig.get_path('scripts')}"
for argument, want in (("--version", f"forebay {forebay.__version__}"), ("info", "optional:")):
    done = subprocess.run([command, argument], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and want in done.stdout, (argument, done)
print("ok", "(iterated on the GPU)" if gpu else "(iterated on the CPU: no GPU)")
