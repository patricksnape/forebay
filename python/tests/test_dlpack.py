"""Pipeline.to_dlpack / to_numpy: batches without an array library. Batch arrays are forebay's own
device tensors (DLPack producers, or raw pointers through GpuTensor.export) or host NumPy copies;
they must equal to_torch's. GPU part: FOREBAY_GPU_TESTS=1 and an NVIDIA GPU."""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)


def _folder(tmp_path, n=40):
    from PIL import Image

    rng = np.random.default_rng(0)
    img = tmp_path / "img" / "a"
    img.mkdir(parents=True)
    for i in range(n):
        h, w = int(rng.integers(80, 160)), int(rng.integers(80, 160))
        y, x = np.mgrid[0:h, 0:w]
        a = np.stack([(x * 255 // w), (y * 255 // h), ((x + y + 37 * i) % 256)], -1).astype(
            np.uint8
        )
        Image.fromarray(a).save(img / f"{i:03d}.jpg", quality=90)
    root = str(tmp_path / "ds")
    os.makedirs(root)
    fb.index.files(root, str(tmp_path / "img" / "**" / "*.jpg"), fields_from_path=fb.index.PARENT)
    return root


def _pipe(root, **kw):
    return fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=8, seed=1, shuffle=fb.Shuffle.NONE),
        fb.Image(**kw),
        fb.Fields("label"),
    ).transform(fb.Resize(56), fb.CenterCrop(48))


def _first(p, n=2):
    out = []
    it = p.steps()
    for i, (_, b) in enumerate(it):
        out.append(b)
        if i + 1 == n:
            break
    it.close()
    return out


def test_libraries_registered():
    from forebay._arrays import adapter

    assert {"dlpack", "numpy"} <= set(fb._arrays._LIBRARIES)
    with pytest.raises(ValueError, match="dlpack"):
        adapter("tensorflow", 0)


@gpu
def test_dlpack_batches_equal_torch(tmp_path):
    torch = pytest.importorskip("torch")
    root = _folder(tmp_path)
    ref = [
        b["image"].cpu().numpy()
        for b in _first(
            _pipe(root).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
        )
    ]
    got = _first(_pipe(root).to_dlpack(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
    t = got[0]["image"]
    assert isinstance(t, _forebay.GpuTensor) and t.dtype == "uint8" and t.shape == [8, 3, 48, 48]
    assert t.strides is None and t.device == 0 and t.nbytes == 8 * 3 * 48 * 48
    # Labels come from the lane on the GPU, like the images; per-item metadata is NumPy on the host.
    assert isinstance(got[0]["label"], _forebay.GpuTensor) and got[0]["label"].dtype == "int64"
    assert isinstance(got[0]["row"], np.ndarray)
    # Any DLPack consumer: torch here (consumes the tensor, once).
    a = torch.from_dlpack(t)
    assert np.array_equal(a.cpu().numpy(), ref[0])
    with pytest.raises(RuntimeError, match="already exported"):
        t.__dlpack__()
    # Raw pointer export on a stream, read through __cuda_array_interface__ (zero-copy).
    s = torch.cuda.Stream()
    with got[1]["image"].export(s.cuda_stream) as v:
        cai = v.__cuda_array_interface__
        assert cai["version"] == 3 and cai["typestr"] == "|u1" and cai["shape"] == (8, 3, 48, 48)
        assert (
            cai["data"] == (v.ptr, False)
            and cai["stream"] == s.cuda_stream
            and cai["strides"] is None
        )
        assert v.nbytes == 8 * 3 * 48 * 48 and v.dtype == "uint8"
        with torch.cuda.stream(s):
            b = torch.as_tensor(v, device="cuda").clone()
        s.synchronize()
    assert v.released
    with pytest.raises(RuntimeError, match="released"):
        v.ptr  # noqa: B018
    # Idempotent.
    v.release()
    assert np.array_equal(b.cpu().numpy(), ref[1])


@gpu
def test_export_rejects_ambiguous_stream_and_reinterprets(tmp_path):
    root = _folder(tmp_path)
    (b,) = _first(_pipe(root).to_dlpack(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))), 1)
    t = b["image"]
    with pytest.raises(ValueError, match="ambiguous"):
        t.export(0)
    # __dlpack__ validates the stream like export, before handing over.
    for bad in (0, -5):
        with pytest.raises(ValueError):
            t.__dlpack__(stream=bad)
    with pytest.raises(ValueError, match="bytes"):
        t.reinterpret("float32", [7])
    # The failed call left `t` usable.
    u = t.reinterpret("int32", [8, 3 * 48 * 48 // 4])
    assert u.dtype == "int32" and u.shape == [8, 3 * 48 * 48 // 4]
    with pytest.raises(RuntimeError, match="already exported"):
        t.nbytes  # noqa: B018
    out = np.empty(u.nbytes, np.uint8)
    u.copy_to_host(out)
    assert out.any()


@gpu
def test_numpy_batches_equal_torch(tmp_path):
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    aug = (fb.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),)
    ref = _first(
        _pipe(root)
        .transform(*aug)
        .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    )
    got = _first(
        _pipe(root)
        .transform(*aug)
        .to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    )
    for r, g in zip(ref, got):
        assert isinstance(g["image"], np.ndarray) and g["image"].dtype == np.float32
        assert np.array_equal(g["image"], r["image"].cpu().numpy())
        assert np.array_equal(g["label"], r["label"].cpu().numpy())


@gpu
def test_numpy_needs_no_torch(tmp_path):
    """to_numpy / to_dlpack iterate, forebay's own GPU stages included, with torch and JAX
    unimportable (the only mandatory dependency is NumPy)."""
    root = _folder(tmp_path)
    code = f"""
import sys
sys.modules["torch"] = None; sys.modules["jax"] = None
import forebay as fb
p = (fb.Pipeline(fb.Plan(fb.Dataset({root!r}), global_batch_size=8, shuffle=fb.Shuffle.NONE), fb.Image(), fb.Fields("label"))
     .transform(fb.Resize(56), fb.CenterCrop(48), fb.HFlip(0.5), fb.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))).to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
it = p.steps()
_, b = next(it)
it.close()
assert b["image"].shape == (8, 3, 48, 48) and b["image"].dtype == "float32", b["image"]
print("ok")
"""  # noqa: E501
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tempfile.gettempdir(),
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-3000:]


@gpu
def test_a_stage_reads_labels_in_place():
    """A stage reading a lane GPU tensor it does not replace (mixup's labels) borrows it: the batch
    still has it."""
    with tempfile.TemporaryDirectory() as d:
        root = _folder(__import__("pathlib").Path(d), n=16)
        p = (
            _pipe(root)
            .transform(fb.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)))
            .mixup(fb.Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, num_classes=4))
        )
        # to_numpy copies every GPU tensor, the labels included, once mixed.
        got = _first(p.to_numpy(0))
        assert all(isinstance(b["label"], np.ndarray) and b["target"].shape == (8, 4) for b in got)
        b = _first(p.to_dlpack(0), n=1)[0]
        t = b["label"]
        assert isinstance(t, _forebay.GpuTensor)
        raw = np.empty(t.nbytes, np.uint8)
        # Still the batch's: not exported by the stage.
        t.copy_to_host(raw)
        assert np.array_equal(raw.view(np.int64), got[0]["label"])
