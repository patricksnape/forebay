"""Video on a GPU where NVDEC's library does not load, as in a container without the `video` driver
capability. The pipelines run with FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg."""

import importlib
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import _forebay

# (the package has a function of the module's name)
capabilities = importlib.import_module("forebay.capabilities")

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA GPU",
)
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
MISSING = "could not load libnvcuvid"


@pytest.fixture
def dataset(tmp_path: Path) -> str:
    v = tmp_path / "0.mp4"
    source = "testsrc=duration=2:size=64x48:rate=10"
    encode = ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)]
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, *encode], check=True)
    out = str(tmp_path / "ds")
    forebay.index.table(out, {"media": [str(v)]}, file_columns={"media": forebay.index.File()})
    return out


def pipeline(
    dataset: str, decode: forebay.VideoDecode = forebay.VideoDecode.AUTO
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(dataset),
        global_batch_size=2,
        seed=0,
        units=forebay.Clips(frames=4, fps=10),
    )
    return forebay.Pipeline(plan, forebay.Video(decode=decode)).transform(forebay.Resize((32, 32)))


def first(pipe: forebay.Pipeline) -> np.ndarray:
    it = pipe.to_torch("cuda:0").steps()
    try:
        return next(it)[1]["video"].cpu().numpy()
    finally:
        it.close()


@gpu
def test_the_default_decodes_on_the_cpu_and_warns(
    dataset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    want = first(pipeline(dataset, forebay.VideoDecode.CPU))
    monkeypatch.setattr(capabilities, "nvdec_load_error", lambda: MISSING)
    pipe = pipeline(dataset).to_torch("cuda:0")
    assert pipe._video is not None
    decode, sessions, threads = pipe._video_decode(pipe._video)
    assert decode is forebay.VideoDecode.CPU and sessions == 0 and threads > 0
    with pytest.warns(UserWarning, match=f"decoded on the CPU only: {MISSING}.*video"):
        got = first(pipeline(dataset))
    np.testing.assert_array_equal(got, want)


@gpu
def test_decoding_on_the_cpu_alone_uses_the_loaders_threads(dataset: str) -> None:
    def threads(decode: forebay.VideoDecode, n: int | None = None) -> int:
        tuning = forebay.Tuning(loader=forebay.tuning.Loader(threads=n))
        pipe = pipeline(dataset, decode).tuned(tuning).to_torch("cuda:0")
        assert pipe._video is not None
        return pipe._video_decode(pipe._video)[2]

    cores = forebay.host.cores()
    assert threads(forebay.VideoDecode.CPU) == cores
    assert threads(forebay.VideoDecode.CPU, 3) == 3
    assert threads(forebay.VideoDecode.HYBRID) == max(1, cores // 2)
    assert threads(forebay.VideoDecode.NVDEC) == 0


@gpu
def test_a_chosen_decoder_does_not_warn(dataset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "nvdec_load_error", lambda: MISSING)
    pipe = pipeline(dataset, forebay.VideoDecode.HYBRID).to_torch("cuda:0")
    assert pipe._video is not None
    assert pipe._video_decode(pipe._video)[0] is forebay.VideoDecode.HYBRID
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first(pipeline(dataset, forebay.VideoDecode.CPU))


@gpu
def test_the_default_uses_nvdec_where_it_loads(dataset: str) -> None:
    if capabilities.nvdec_load_error() is not None:
        pytest.skip("this driver has no NVDEC library")
    pipe = pipeline(dataset).to_torch("cuda:0")
    assert pipe._video is not None
    assert pipe._video_decode(pipe._video)[0] is forebay.VideoDecode.HYBRID


def test_a_cpu_pipeline_does_not_warn(dataset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "nvdec_load_error", lambda: MISSING)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        it = pipeline(dataset).to_numpy().steps()
        next(it)
        it.close()
