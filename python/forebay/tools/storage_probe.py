"""Measure what near-lossless video would save on *your* frames.

What `Pipeline.explain()` suggests
for lossless image sequences such as optical-flow / depth / tracking frames stored as PNG).

    python -m forebay.tools.storage_probe FRAMES_DIR [FRAMES_DIR ...] [--frames 48] [--crf 10]

Each directory is a frame sequence (sorted image files). The first --frames of each are encoded as
HEVC 4:4:4 at --crf (keyframe every 8 frames: random access to short clips) and, for reference,
H.264 4:2:0 CRF 18; reported: size vs the source files, PSNR and per-pixel error after decoding back
to RGB.

Not offered: lossless RGB video (x265 lossless / x264rgb qp 0). It decodes exactly (forebay's 4:4:4
path handles it) but, measured on MPI-Sintel on an RTX 2060 SUPER, it is only ~1.4x smaller than PNG
and 4-8x slower to decode (NVDEC 87-90, libavcodec 25-34 frames/s per thread vs PNG 208): store PNG
for exact data.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from collections.abc import Sequence

import numpy as np

from forebay._typing import U8

IMG = (".png", ".jpg", ".jpeg", ".ppm", ".bmp", ".tif", ".tiff", ".webp")


def _rgb(args: Sequence[str], w: int, h: int) -> U8:
    out = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            *args,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)


def probe(
    d: str, n: int, crf: int
) -> tuple[int, int, dict[str, tuple[float, float, float, float]]] | None:
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG))[:n]
    if len(files) < 2:
        return None
    src_bytes = sum(os.path.getsize(os.path.join(d, f)) for f in files)
    with tempfile.TemporaryDirectory() as t:
        lst = os.path.join(t, "list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{os.path.join(d, x)}'\nduration 0.04\n" for x in files)
        ref = None
        w = h = 0
        res: dict[str, tuple[float, float, float, float]] = {}
        for name, enc in [
            (
                "hevc444-crf%d" % crf,
                [
                    "-c:v",
                    "libx265",
                    "-pix_fmt",
                    "yuv444p",
                    "-x265-params",
                    f"crf={crf}:keyint=8:log-level=error",
                ],
            ),
            ("h264-420-crf18", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-g", "8"]),
        ]:
            out = os.path.join(t, name + ".mkv")
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    lst,
                    "-fps_mode",
                    "passthrough",
                    *enc,
                    out,
                ],
                check=True,
            )
            if ref is None:
                probe_wh = (
                    subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=width,height",
                            "-of",
                            "csv=p=0",
                            out,
                        ],
                        capture_output=True,
                        text=True,
                    )
                    .stdout.strip()
                    .split(",")
                )
                w, h = int(probe_wh[0]), int(probe_wh[1])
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


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--crf", type=int, default=10)
    a = ap.parse_args(argv)
    print(
        "| sequence | frames | codec | smaller than source | PSNR "
        "| mean |err| | p99.9 |err| (0-255) |"
    )
    print("|---|---|---|---|---|---|---|")
    for d in a.dirs:
        r = probe(d, a.frames, a.crf)
        if r is None:
            print(f"| {d} | <2 frames | | | | | |")
            continue
        n, _, res = r
        for name, (ratio, psnr, mean, p999) in res.items():
            print(
                f"| {os.path.basename(d.rstrip('/'))} | {n} | {name} | {ratio:.1f}x "
                f"| {psnr:.1f} dB | {mean:.2f} | {p999:.0f} |"
            )


if __name__ == "__main__":
    main()
