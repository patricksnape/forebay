"""Measure what near-lossless video would save on *your* frames: `forebay video-savings`.

`Pipeline.explain()` suggests it for lossless image sequences, such as optical-flow, depth and
tracking frames stored as PNG.

Each directory is a frame sequence (sorted image files). The first `n` of each are encoded as
HEVC 4:4:4 at `crf` (keyframe every 8 frames: random access to short clips) and, for reference,
H.264 4:2:0 CRF 18; reported: size vs the source files, PSNR and per-pixel error after decoding back
to RGB.

Not offered: lossless RGB video (x265 lossless / x264rgb qp 0). It decodes exactly (forebay's 4:4:4
path handles it) but, measured on MPI-Sintel on an RTX 2060 SUPER, it is only ~1.4x smaller than PNG
and 4-8x slower to decode (NVDEC 87-90, libavcodec 25-34 frames/s per thread vs PNG 208): store PNG
for exact data.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence

import numpy as np

from forebay._typing import U8

IMG = (".png", ".jpg", ".jpeg", ".ppm", ".bmp", ".tif", ".tiff", ".webp")

_FFMPEG = ("ffmpeg", "-hide_banner", "-loglevel", "error")


def _run(args: Sequence[str]) -> bytes:
    """What the program `args` prints.

    Raises:
        ValueError: It failed; the message has what it said."""
    done = subprocess.run(args, capture_output=True)
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip()
        raise ValueError(f"{args[0]} failed on the frames: {said[-500:]}")
    return done.stdout


def _rgb(args: Sequence[str], w: int, h: int) -> U8:
    out = _run([*_FFMPEG, *args, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)


def _listed(path: str) -> str:
    """`path` as an entry of ffmpeg's concat list.

    A relative entry is taken from the list's directory, so this is absolute."""
    quoted = os.path.abspath(path).replace("'", "'\\''")
    return f"file '{quoted}'\nduration 0.04\n"


def video_savings(
    frames_dir: str, frames: int, crf: int
) -> tuple[int, int, dict[str, tuple[float, float, float, float]]]:
    """Encode the first `frames` images of `frames_dir` as video, and measure it.

    Returns:
        The number of frames, the bytes of their files, and per codec: how many times smaller the
        video is, its PSNR, and the mean and 99.9th percentile of the pixels' errors.

    Raises:
        FileNotFoundError: `frames_dir` or the ffmpeg program does not exist.
        ValueError: `frames_dir` has fewer than two images, or ffmpeg cannot read them."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise FileNotFoundError("this needs the ffmpeg and ffprobe programs on PATH")
    files = sorted(
        f for f in os.listdir(frames_dir) if f.lower().endswith(IMG) and not f.startswith(".")
    )[:frames]
    if len(files) < 2:
        raise ValueError(
            f"{frames_dir!r} has {len(files)} images ({', '.join(IMG)}), and a sequence needs two "
            "or more"
        )
    d = frames_dir
    src_bytes = sum(os.path.getsize(os.path.join(d, f)) for f in files)
    with tempfile.TemporaryDirectory() as t:
        lst = os.path.join(t, "list.txt")
        with open(lst, "w") as f:
            f.writelines(_listed(os.path.join(d, x)) for x in files)
        ref = None
        w = h = 0
        res: dict[str, tuple[float, float, float, float]] = {}
        x265 = ["-c:v", "libx265", "-pix_fmt", "yuv444p"]
        x264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        for name, enc in [
            (f"hevc444-crf{crf}", [*x265, "-x265-params", f"crf={crf}:keyint=8:log-level=error"]),
            ("h264-420-crf18", [*x264, "-crf", "18", "-g", "8"]),
        ]:
            out = os.path.join(t, name + ".mkv")
            concat = ["-f", "concat", "-safe", "0", "-i", lst, "-fps_mode", "passthrough"]
            _run([*_FFMPEG, *concat, *enc, out])
            if ref is None:
                size = ["-select_streams", "v:0", "-show_entries", "stream=width,height"]
                wh = _run(["ffprobe", "-v", "error", *size, "-of", "csv=p=0", out]).decode()
                w, h = (int(x) for x in wh.strip().split(",")[:2])
                ref = np.stack([_rgb(["-i", os.path.join(d, x)], w, h)[0] for x in files]).astype(
                    np.float64
                )
            got = _rgb(["-i", out], w, h)[: len(ref)].astype(np.float64)
            err = np.abs(got - ref)
            mse = (err**2).mean()
            res[name] = (
                src_bytes / os.path.getsize(out),
                10 * np.log10(255**2 / max(mse, 1e-12)),
                err.mean(),
                np.percentile(err, 99.9),
            )
    return len(files), src_bytes, res
