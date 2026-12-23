"""`forebay info`, `forebay calibrate` and `forebay video-savings`: this machine and your frames."""

from __future__ import annotations

import argparse
import dataclasses
import os

from forebay._cli._parser import Command, print_json


def _info(a: argparse.Namespace) -> None:
    import forebay

    found = forebay.capabilities()
    if a.json:
        print_json({**dataclasses.asdict(found), "gpu": found.gpu})
    else:
        print(found)


def _calibrate(a: argparse.Namespace) -> None:
    from forebay import _calibrate as c

    m = c.calibrate(a.videos or ())
    path = c.save(m, a.json_path or c.DEFAULT_PATH)
    if a.json:
        print_json({**m, "json_path": os.path.abspath(path)})
        return
    machine, picture = m["machine"], m["picture_px"]
    print(f"{machine['gpu']} / {machine['cpu']} ({machine['cores']} threads)")
    if picture is None:
        print("NVDEC: could not fit the fixed cost")
    else:
        print(
            f"NVDEC H.264 (3 sessions): {m['nvdec_fps_360p']:.0f} fps at 360p, "
            f"{m['nvdec_fps_720p']:.0f} at 720p; fixed cost per picture ~ {picture / 1e6:.2f} MP"
        )
    print(
        f"CPU (libavcodec, 1 thread): {m['cpu_decode_ns_per_px']:.1f} ns per pixel per frame "
        f"({m['cpu_decode_source']})"
    )
    if f := m["nvdec_files"]:
        print(
            f"NVDEC on your {f['files']} videos (3 sessions): {f['fps']:.0f} fps at "
            f"{f['px'] / 1e3:.0f} kpx, {f['bytes_per_frame'] / 1e3:.1f} KB per frame"
        )
    nvcomp = m["nvcomp_zstd_gbps"]
    print(
        f"pinned H2D {m['h2d_gbps']:.1f} GB/s; nvCOMP zstd "
        + (f"{nvcomp:.1f} GB/s" if nvcomp else "not installed")
    )
    print(f"written to {path}, which the estimates on this machine use")


def _video_savings(a: argparse.Namespace) -> None:
    from forebay._video_savings import video_savings

    found = [(d, *video_savings(d, a.frames, a.crf)) for d in a.frames_dirs]
    if a.json:
        names = ("times_smaller", "psnr_db", "mean_error", "p999_error")
        print_json(
            [
                {
                    "frames_dir": os.path.abspath(d),
                    "frames": n,
                    "source_bytes": size,
                    "codecs": {c: dict(zip(names, map(float, v))) for c, v in codecs.items()},
                }
                for d, n, size, codecs in found
            ]
        )
        return
    print("| sequence | frames | codec | smaller than source | PSNR | mean error | p99.9 error |")
    print("|---|---|---|---|---|---|---|")
    for d, n, _, codecs in found:
        name = os.path.basename(os.path.abspath(d))
        for codec, (ratio, psnr, mean, p999) in codecs.items():
            print(
                f"| {name} | {n} | {codec} | {ratio:.1f}x | {psnr:.1f} dB | {mean:.2f} "
                f"| {p999:.0f} |"
            )


def add(commands: Command) -> None:
    """Add `forebay info`, `forebay calibrate` and `forebay video-savings`."""
    commands.leaf(
        "info",
        _info,
        "what this install can do on this machine",
        "Print the version, the GPUs, the decoders that work on them, and what is missing. Add it "
        "to a bug report.",
        python="forebay.capabilities",
    ).json()
    p = commands.leaf(
        "calibrate",
        _calibrate,
        "measure this machine's decoders, for the estimates of explain and plan_view",
        "Measure how fast this machine decodes video and copies to the GPU. The estimates of "
        "Pipeline.explain and PlanView.estimate then use its numbers. Takes about a minute, and "
        "needs ffmpeg and an NVIDIA GPU.",
    )
    p.several("videos", "FILE", "videos to measure too, such as your own (default: test clips)")
    p.option("json_path", "where to write the numbers (default: where the estimates look)",
             metavar="FILE").json()  # fmt: skip
    p = commands.leaf(
        "video-savings",
        _video_savings,
        "measure what near-lossless video would save on image sequences",
        "Encode the first frames of each directory as video, and print how much smaller the video "
        "is than the files and how far its pixels are from theirs (0-255). Needs ffmpeg.",
    )
    p.positional("frames_dirs", "directories that each hold one sequence of images", many=True)
    p.option("frames", "how many frames of each to encode", type=int, default=48, metavar="N")
    p.option(
        "crf", "the quality of the HEVC 4:4:4 video (lower is better)", type=int, default=10
    ).json()
