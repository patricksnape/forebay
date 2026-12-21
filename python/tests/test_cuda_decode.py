"""GPU test (FOREBAY_GPU_TESTS=1, an NVIDIA GPU): NVDEC -> DLPack -> torch."""

import os
import shutil
import subprocess

import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1"
    or not _forebay.HAS_CUDA
    or shutil.which("ffmpeg") is None,
    reason="needs FOREBAY_GPU_TESTS=1, an NVIDIA platform (not macOS), and ffmpeg",
)


def _clip(tmp_path):
    es = tmp_path / "clip.h264"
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
            "testsrc2=size=320x180:rate=30",
            "-t",
            "1",
            "-c:v",
            "h264_nvenc",
            "-bsf:v",
            "h264_mp4toannexb",
            "-f",
            "h264",
            str(es),
        ],
        check=True,
    )
    return es.read_bytes()


def test_rgb_frames_to_torch_close_to_ffmpeg(tmp_path):
    """Same maths as swscale (bilinear, accurate rounding, full chroma interpolation) but float vs
    fixed point: values agree exactly almost everywhere and never differ by more than 1."""
    torch = pytest.importorskip("torch")
    data = _clip(tmp_path)
    dec = fb.VideoDecoder(fb.Codec.H264, output=fb.VideoOutput.RGB)
    frames = dec.feed(data) + dec.finish()
    assert len(frames) == 30
    ref = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "-",
            "-vf",
            "scale=in_range=tv:in_color_matrix=bt601:flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        input=data,
        capture_output=True,
        check=True,
    ).stdout
    ref = torch.frombuffer(bytearray(ref), dtype=torch.uint8).view(30, 180, 320, 3)
    differing = 0
    for i, f in enumerate(frames):
        t = torch.from_dlpack(f)
        assert (
            t.device.type == "cuda" and t.dtype == torch.uint8 and tuple(t.shape) == (180, 320, 3)
        )
        d = (t.cpu().int() - ref[i].int()).abs()
        assert d.max().item() <= 1, f"frame {i}: max |diff| {d.max().item()}"
        differing += int((d > 0).sum())
    assert differing / ref.numel() < 0.005
    with pytest.raises(RuntimeError):
        torch.from_dlpack(frames[0])


def test_resized_planar(tmp_path):
    torch = pytest.importorskip("torch")
    dec = fb.VideoDecoder(fb.Codec.H264, output=fb.VideoOutput.RGB_PLANAR, size=(64, 48))
    frames = dec.feed(_clip(tmp_path)) + dec.finish()
    t = torch.from_dlpack(frames[0])
    assert tuple(t.shape) == (3, 48, 64)
