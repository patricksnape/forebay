r"""Measure this machine's decode and transfer costs for forebay.explain().

    python -m forebay.tools.calibrate [--video FILE ...] \
        [--json-path ~/.cache/forebay/calibration.json]

explain() estimates gains from per-machine constants. Without a calibration they are the defaults
fitted on an RTX 2060 SUPER + Ryzen 5 3600; with one (for the same GPU and CPU) they are this
machine's:
- NVDEC: decode time per frame ~ a fixed cost + pixels: two synthetic H.264 resolutions through
  forebay's decoder (3 concurrent sessions, as the video engine) give the fixed cost in equivalent
  pixels (PICTURE_PX) and frames/s.
- CPU decode: libavcodec (FFmpeg, the library forebay's CPU path uses), one thread, ns per pixel per
  decoded frame, on `--video` files (your data: best) or else the synthetic clips.
- NVDEC on `--video` files too (3 sessions): frames/s at their resolution and bitrate, the
  reference plan_view().estimate() scales from (decode cost grows with bitrate, not only pixels: on
  K400 320p the synthetic 12 Mbit/s reference predicted 1.8x too slow).
The synthetic clips carry film-grain noise (~12 Mbit/s at 720p): a clean test pattern decodes ~3x
cheaper than real footage (2.0 vs 6.2 ns/px on a Ryzen 5 3600; K400 clips 5.2).
- Pinned host -> GPU bandwidth, and nvCOMP zstd decompression rate when nvidia-libnvcomp is
  installed.
Needs ffmpeg (to make the test clips) and an NVIDIA GPU. Takes ~1 minute.
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence

from forebay._typing import JSON
from forebay.host import cores

DEFAULT_PATH = os.path.expanduser("~/.cache/forebay/calibration.json")


def machine() -> JSON:
    """GPU and CPU model, which a calibration belongs to."""
    cpu = platform.processor() or ""
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu = ""
    try:
        import torch

        gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {"gpu": gpu, "cpu": cpu, "cores": cores()}


def load(json_path: str = DEFAULT_PATH) -> JSON | None:
    """This machine's calibration, or None (missing, or made on another GPU / CPU)."""
    try:
        c: JSON = json.loads(pathlib.Path(json_path).read_text())
    except (OSError, ValueError):
        return None
    m = machine()
    if c.get("machine", {}).get("gpu") != m["gpu"] or c.get("machine", {}).get("cpu") != m["cpu"]:
        return None
    return c


def _clip(dir_: str, w: int, h: int, frames: int = 240) -> tuple[str, int]:
    p = os.path.join(dir_, f"cal_{w}x{h}.h264")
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
            f"testsrc2=size={w}x{h}:rate=30",
            "-frames:v",
            str(frames),
            "-vf",
            "noise=alls=18:allf=t+u",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-g",
            "30",
            "-bf",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "h264",
            p,
        ],
        check=True,
    )
    return p, frames


def _nvdec_fps(path: str, frames: int, sessions: int = 3, reps: int = 3) -> float:
    """Aggregate frames/s of `sessions` concurrent decoders.

    The video engine runs 3 NVDEC sessions; one
    alone overstates the per-picture cost: 0.52 vs 0.22 MP on an RTX 2060 SUPER."""
    import threading

    import torch

    from forebay import _forebay as fb

    data = pathlib.Path(path).read_bytes()

    def work(n: int) -> None:
        for _ in range(n):
            d = fb.VideoDecoder("h264", output="rgb")
            out = d.feed(data) + d.finish()
            assert len(out) == frames, (len(out), frames)

    work(1)
    torch.cuda.synchronize()
    ts = [threading.Thread(target=work, args=(reps,)) for _ in range(sessions)]
    t = time.perf_counter()
    for x in ts:
        x.start()
    for x in ts:
        x.join()
    torch.cuda.synchronize()
    return sessions * reps * frames / (time.perf_counter() - t)


def _cpu_ns_per_px(path: str, w: int, h: int, frames: int) -> float:
    t = time.perf_counter()
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            path,
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return (time.perf_counter() - t) * 1e9 / (frames * w * h)


def _nvdec_files(paths: Sequence[str], sessions: int = 3) -> JSON | None:
    """NVDEC frames/s over the files' video streams (copied to Annex B with ffmpeg).

    Also the mean pixels
    and bytes per frame."""
    import threading

    import torch

    from forebay import _forebay as fb

    streams: list[tuple[str, bytes, int]] = []
    with tempfile.TemporaryDirectory() as d:
        for i, p in enumerate(paths):
            codec = (
                subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=codec_name,width,height",
                        "-of",
                        "csv=p=0",
                        p,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                .stdout.strip()
                .split(",")
            )
            name, w, h = codec[0], int(codec[1]), int(codec[2])
            if name not in ("h264", "hevc"):
                continue
            out = os.path.join(d, f"{i}.{name}")
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    p,
                    "-map",
                    "0:v:0",
                    "-c:v",
                    "copy",
                    "-bsf:v",
                    f"{name}_mp4toannexb",
                    "-f",
                    name,
                    out,
                ],
                check=True,
            )
            streams.append((name, pathlib.Path(out).read_bytes(), w * h))
    if not streams:
        return None

    def work(chunk: Sequence[tuple[str, bytes, int]], frames: list[int]) -> None:
        n = 0
        for name, data, _ in chunk:
            dec = fb.VideoDecoder(name, output="rgb")
            n += len(dec.feed(data) + dec.finish())
        frames.append(n)

    # Warm up.
    work(streams[:1], [])
    torch.cuda.synchronize()
    parts = [streams[i::sessions] for i in range(sessions)]
    counts: list[int] = []
    ts = [threading.Thread(target=work, args=(c, counts)) for c in parts if c]
    t = time.perf_counter()
    for x in ts:
        x.start()
    for x in ts:
        x.join()
    torch.cuda.synchronize()
    frames = sum(counts)
    dt = time.perf_counter() - t
    px = sum(p for _, _, p in streams) / len(streams)
    return {
        "fps": frames / dt,
        "px": px,
        "bytes_per_frame": sum(len(b) for _, b, _ in streams) / max(frames, 1),
        "files": len(streams),
    }


def _cpu_ns_per_px_files(paths: Sequence[str]) -> float:
    """Mean one-thread libavcodec cost over real files (pixels x frames from ffprobe)."""
    px = 0
    for p in paths:
        r = (
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=width,height,nb_read_frames",
                    "-of",
                    "csv=p=0",
                    p,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .split(",")
        )
        px += int(r[0]) * int(r[1]) * int(r[2])
    t = time.perf_counter()
    for p in paths:
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-i",
                p,
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
    return (time.perf_counter() - t) * 1e9 / max(px, 1)


def _h2d_gbps() -> float:
    import torch

    n = 256 << 20
    src = torch.empty(n, dtype=torch.uint8).pin_memory()
    dst = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(5):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    return 5 * n / (time.perf_counter() - t) / 1e9


def _nvcomp_gbps() -> float | None:
    try:
        import numpy as np
        import torch

        # A submodule import: nvidia is a namespace package.
        import nvidia.nvcomp as nvcomp
    except ImportError:
        return None
    import zstandard as zs

    rng = np.random.default_rng(0)
    raw = (rng.standard_normal(16 << 20).astype(np.float32) * 10).astype(np.float16).tobytes()
    cz = zs.ZstdCompressor(level=3)
    ch = 32 << 10
    items = [cz.compress(raw[i : i + ch]) for i in range(0, len(raw), ch)]
    buf = torch.frombuffer(bytearray(b"".join(items)), dtype=torch.uint8).cuda()
    offs = np.cumsum([0] + [len(b) for b in items[:-1]]).tolist()
    arr = nvcomp.as_arrays(buf, offs, [len(b) for b in items])
    codec = nvcomp.Codec(algorithm="Zstd", bitstream_kind=nvcomp.BitstreamKind.RAW)
    for _ in range(3):
        codec.decode(arr)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        codec.decode(arr)
    torch.cuda.synchronize()
    return 20 * len(raw) / (time.perf_counter() - t) / 1e9


def calibrate(videos: Sequence[str] = ()) -> JSON:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("calibrate needs ffmpeg on PATH (to make the H.264 test clips)")
    with tempfile.TemporaryDirectory() as d:
        (p1, n1), (p2, n2) = _clip(d, 640, 360), _clip(d, 1280, 720)
        px1, px2 = 640 * 360, 1280 * 720
        # time/frame = a + b * px -> PICTURE_PX = a / b; median of 3 fits (single runs vary ~30%).
        fits: list[tuple[float, float, float, float]] = []
        for _ in range(3):
            f1, f2 = _nvdec_fps(p1, n1), _nvdec_fps(p2, n2)
            t1, t2 = 1 / f1, 1 / f2
            b = (t2 - t1) / (px2 - px1)
            fits.append((t1 - b * px1, b, f1, f2))
        fits.sort(key=lambda x: x[0] / x[1] if x[1] > 0 else 0.0)
        a, b, f1, f2 = fits[1]
        cpu = (
            _cpu_ns_per_px_files(videos)
            if videos
            else min(_cpu_ns_per_px(p2, 1280, 720, n2), _cpu_ns_per_px(p2, 1280, 720, n2))
        )
    return {
        "version": 1,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": machine(),
        "nvdec_fps_360p": f1,
        "nvdec_fps_720p": f2,
        "picture_px": max(a / b, 0.0) if b > 0 else None,
        "cpu_decode_ns_per_px": cpu,
        "cpu_decode_source": f"{len(videos)} given videos" if videos else "synthetic (grain) 720p",
        "nvdec_files": _nvdec_files(videos) if videos else None,
        "h2d_gbps": _h2d_gbps(),
        "nvcomp_zstd_gbps": _nvcomp_gbps(),
    }


def main() -> None:
    args = sys.argv[1:]
    out = args[args.index("--json-path") + 1] if "--json-path" in args else DEFAULT_PATH
    videos: list[str] = []
    if "--video" in args:
        i = args.index("--video") + 1
        while i < len(args) and not args[i].startswith("--"):
            videos.append(args[i])
            i += 1
    c = calibrate(videos)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pathlib.Path(out).write_text(json.dumps(c, indent=2))
    pp = c["picture_px"]
    print(f"{c['machine']['gpu']} / {c['machine']['cpu']} ({c['machine']['cores']} threads)")
    print(
        f"NVDEC H.264 (3 sessions): {c['nvdec_fps_360p']:.0f} fps at 360p, "
        f"{c['nvdec_fps_720p']:.0f} at 720p; fixed cost per picture ~ {pp / 1e6:.2f} MP"
        if pp is not None
        else "NVDEC: could not fit the fixed cost"
    )
    print(
        f"CPU (libavcodec, 1 thread): {c['cpu_decode_ns_per_px']:.1f} ns per pixel per frame "
        f"({c['cpu_decode_source']})"
    )
    f = c.get("nvdec_files")
    if f:
        print(
            f"NVDEC on your {f['files']} videos (3 sessions): {f['fps']:.0f} fps at "
            f"{f['px'] / 1e3:.0f} kpx, {f['bytes_per_frame'] / 1e3:.1f} KB per frame (plan_view "
            "estimates scale from this)"
        )
    nv = c["nvcomp_zstd_gbps"]
    print(
        f"pinned H2D {c['h2d_gbps']:.1f} GB/s; nvCOMP zstd "
        + (f"{nv:.1f} GB/s" if nv else "not installed")
    )
    print(f"-> {out} (forebay.explain uses it on this machine)")


if __name__ == "__main__":
    main()
