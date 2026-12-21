"""A loop that keeps batches never stalls the pipeline: when it holds every output buffer of a lane and asks for the
next batch, the lane makes another (a trainer with gradient accumulation holds an optimizer step's micro-batches
while it fetches the next step's). The batches it keeps stay intact."""

import os
import shutil
import subprocess
import threading
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay as fb

#: Batches kept: more than any lane's output buffers by default (10 with prefetch, 4 without).
KEPT = 24

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
media = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]


def _host(v: Any) -> Any:
    """A host copy of a batch value (arrays and tensors; other values as they are)."""
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy().copy()
    return np.array(v, copy=True) if isinstance(v, np.ndarray) else v


def _keep(pipe: fb.Pipeline, device: str, n: int = KEPT, timeout: float = 120) -> None:
    """Keep `n` batches, each one alive while the next is fetched; fail if the pipeline stalls, or if a kept
    batch changed since it was delivered."""
    out = pipe.to_numpy() if device == "cpu" else pipe.to_torch("cuda:0")
    kept: list[dict[str, Any]] = []
    copies: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            it = iter(out)
            for _ in range(n):
                _, b = next(it)
                kept.append(b)
                copies.append({k: _host(v) for k, v in b.items()})
        except BaseException as e:  # (re-raised on the test's thread)
            errors.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), f"the pipeline stalled after {len(kept)} kept batches"
    if errors:
        raise errors[0]
    if device == "cuda":
        import torch

        torch.cuda.synchronize()
    for i, (b, c) in enumerate(zip(kept, copies)):
        for k, v in c.items():
            if isinstance(v, np.ndarray):
                assert np.array_equal(_host(b[k]), v, equal_nan=v.dtype.kind == "f"), (
                    f"kept batch {i}: {k} changed"
                )


def _plan(ds: Any, batch: int = 2, **kw: Any) -> fb.Plan:
    return fb.Plan(
        ds if isinstance(ds, fb.Dataset) else fb.Dataset(ds), global_batch_size=batch, seed=0, **kw
    )


@pytest.fixture(scope="module")
def images(tmp_path_factory: Any) -> str:
    d = tmp_path_factory.mktemp("images")
    paths = []
    for i in range(16):
        p = d / f"{i}.png"
        Image.fromarray(np.full((8, 12, 3), 10 * i, np.uint8)).save(p)
        paths.append(str(p))
    fb.index.table(
        str(d / "ds"),
        {"image": paths, "label": list(range(16))},
        file_columns={"image": fb.index.File()},
    )
    return str(d / "ds")


@pytest.mark.parametrize("device", DEVICES)
def test_image_lane(images: str, device: str) -> None:
    _keep(fb.Pipeline(_plan(images), fb.Image()), device)


@pytest.mark.parametrize("device", DEVICES)
def test_image_lane_with_transforms(images: str, device: str) -> None:
    _keep(
        fb.Pipeline(_plan(images), fb.Image()).transform(fb.RandomResizedCrop(8), fb.HFlip()),
        device,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_lane(tmp_path: Any, device: str) -> None:
    paths = []
    for i in range(16):
        p = tmp_path / f"{i}.bin"
        p.write_bytes(np.full((3, 5), i, np.float32).tobytes())
        paths.append(str(p))
    fb.index.table(
        str(tmp_path / "ds"),
        {"x": paths, "label": list(range(16))},
        file_columns={"x": fb.index.File()},
    )
    _keep(
        fb.Pipeline(
            _plan(str(tmp_path / "ds")), fb.Tensor("x", dtype=fb.DType.FLOAT32, shape=(3, 5))
        ),
        device,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "map"])
def test_token_lane(tmp_path: Any, device: str, mapped: bool) -> None:
    # (with a Python .map there is no prefetch: the lane has max_batches_out buffers, as under the Trainer)
    np.save(tmp_path / "ids.npy", (np.arange(20000) % 60000).astype(np.uint16))
    ix = fb.index.tokens(str(tmp_path / "ds"), str(tmp_path / "*.npy"))
    pipe = fb.Pipeline(_plan(ix.dataset, 4, units=fb.TokenWindows(32)), fb.Tokens())
    _keep(pipe.map(lambda b: {**b, "input_ids": b["tokens"][:, :-1]}) if mapped else pipe, device)


@pytest.mark.parametrize("device", DEVICES)
def test_python_rows(images: str, device: str) -> None:
    _keep(
        fb.Pipeline(_plan(images), fb.Python(lambda s: {"x": np.full(4, s["row"], np.float32)})),
        device,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pinned_mb", [None, 0])
def test_decode_lane(tmp_path: Any, device: str, pinned_mb: float | None) -> None:
    # (on a GPU the outputs are decoded into pinned staging, reused once their upload completes; 0: none)
    rows = [np.full((1 + r % 5, 8), r, np.float32).tobytes() for r in range(40)]
    kind = fb.kinds.Kind(fb.Codec.RAW, dtype=fb.DType.FLOAT32, shape=(None, 8))
    fb.writer.write(
        str(tmp_path / "ds"), {"emb": fb.writer.Blob()}, [{"emb": rows}], kinds={"emb": kind}
    )
    t = fb.Tuning(python=fb.tuning.Python(pinned_mb=pinned_mb))
    _keep(fb.Pipeline(_plan(str(tmp_path / "ds")), fb.Tensor("emb")).tuned(t), device)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="module")
def sounds(tmp_path_factory: Any) -> str:
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("sounds")
    paths = []
    for i in range(4):
        p = str(d / f"{i}.flac")
        _ffmpeg(
            "-f", "lavfi", "-i", f"sine=frequency={200 * (i + 1)}:duration=1:sample_rate=16000", p
        )
        paths.append(p)
    fb.index.table(
        str(d / "ds"),
        {"audio": paths, "label": list(range(4))},
        file_columns={"audio": fb.index.File()},
    )
    return str(d / "ds")


@media
@pytest.mark.parametrize("device", DEVICES)
def test_audio_lane(sounds: str, device: str) -> None:
    _keep(fb.Pipeline(_plan(sounds), fb.Audio()), device)


@pytest.fixture(scope="module")
def videos(tmp_path_factory: Any) -> str:
    """Two 1 s H.264 clips with an AAC track."""
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("videos")
    paths = []
    for i in range(2):
        p = str(d / f"{i}.mp4")
        _ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=1:size=64x48:rate=16",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={300 * (i + 1)}:sample_rate=16000:duration=1",
            "-c:v",
            "libx264",
            "-g",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            p,
        )
        paths.append(p)
    fb.index.table(
        str(d / "ds"), {"media": paths, "label": [0, 1]}, file_columns={"media": fb.index.File()}
    )
    return str(d / "ds")


@media
@pytest.mark.parametrize("device", DEVICES)
def test_video_lane_with_audio(videos: str, device: str) -> None:
    _keep(
        fb.Pipeline(
            _plan(videos, units=fb.Clips(frames=2)),
            fb.Video(audio=fb.ClipAudio(rate=8000, seconds=0.25)),
        ),
        device,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_patch_lane(tmp_path: Any, device: str) -> None:
    from forebay.tools.ingest_volumes import ingest

    rng = np.random.default_rng(0)
    img = rng.integers(-1000, 1000, (20, 20, 20)).astype(np.int16)
    lab = np.zeros(img.shape, np.uint8)
    lab[5:10, 5:10, 5:10] = 1
    ingest(
        str(tmp_path / "vols"), [(img, lab, "case0"), (img[::-1].copy(), lab, "case1")], chunk=16
    )
    units = fb.Boxes(size=(8, 8, 8), per_row=1, centre=fb.Foreground("label", fraction=0.5))
    _keep(
        fb.Pipeline(
            _plan(str(tmp_path / "vols"), units=units),
            fb.Tensor("image", role=fb.Role.IMAGE),
            fb.Tensor("label", role=fb.Role.MASK, belongs_to="image"),
        ),
        device,
    )
