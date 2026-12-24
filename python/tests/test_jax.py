"""Pipeline.to_jax: batches as jax.Array (zero-copy through DLPack) without PyTorch, equal to
to_torch's when both libraries are installed."""

import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
PIL = pytest.importorskip("PIL.Image")
pytest.importorskip("pyarrow")
if not any(d.platform == "gpu" for d in jax.devices()):
    pytest.skip("needs a GPU for JAX", allow_module_level=True)

import forebay as fb  # noqa: E402


@pytest.fixture()
def ds(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(48):
        p = tmp_path / f"{i:03d}.jpg"
        PIL.fromarray(rng.integers(0, 256, (96 + i, 128, 3), dtype=np.uint8)).save(p, quality=90)
        rows.append({"image": str(p), "label": i % 10})
    fb.index.table(str(tmp_path), rows, file_columns={"image": fb.index.File()})
    return str(tmp_path)


def pipe(ds):
    return (
        fb.Pipeline(fb.Plan(fb.Dataset(ds), global_batch_size=8, seed=3), fb.Image())
        .transform(
            fb.RandomResizedCrop(64),
            fb.HFlip(),
            fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
            fb.Normalize(),
            fb.RandomErasing(0.5),
        )
        .mixup(fb.Mixup(num_classes=10))
    )


def batches(p, n=3):
    it, out = p.steps(), []
    for i, (_, b) in enumerate(it):
        out.append(b)
        if i == n - 1:
            break
    it.close()
    return out


def test_to_jax_delivers_jax_arrays_without_torch(ds):
    torch_before = "torch" in sys.modules
    bs = batches(pipe(ds).to_jax(0))
    for b in bs:
        assert isinstance(b["image"], jax.Array) and b["image"].shape == (8, 3, 64, 64)
        assert isinstance(b["target"], jax.Array) and b["target"].shape == (8, 10)
        assert np.allclose(np.asarray(b["target"]).sum(1), 1.0, atol=1e-5)
    # The JAX path never imports PyTorch.
    assert torch_before or "torch" not in sys.modules


def test_to_jax_equals_to_torch(ds):
    pytest.importorskip("torch")
    js, ts = batches(pipe(ds).to_jax(0)), batches(pipe(ds).to_torch("cuda:0"))
    for j, t in zip(js, ts):
        for k in ("image", "target", "label"):
            assert np.array_equal(
                np.asarray(j[k]), t[k].cpu().numpy().astype(np.asarray(j[k]).dtype)
            ), k
