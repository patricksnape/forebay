"""Delivery threads with plain images, tensors, `Pixels` images and tokens."""

import os
from pathlib import Path

import numpy as np
import pytest
from native_path import both
from test_tokens import _megatron, _stream, _tokens

import forebay
from forebay import kernel as K
from forebay import writer

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not os.environ.get("FOREBAY_GPU_TESTS"), reason="needs a GPU (FOREBAY_GPU_TESTS=1)"
)

PLANS = [{}, {"last": forebay.Last.PARTIAL, "global_batch_size": 6}]


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """20 grey images with an array and a number each."""
    out = str(tmp_path_factory.mktemp("plain") / "ds")
    rng = np.random.default_rng(0)
    schema = {
        "image": writer.Image(),
        "x": writer.Tensor(forebay.DType.FLOAT32, (3, 5)),
        "label": "int64",
    }
    rows = 20
    values = {
        "image": list(rng.integers(0, 255, (rows, 16, 12), np.uint8)),
        "x": list(rng.normal(size=(rows, 3, 5)).astype(np.float32)),
        "label": np.arange(rows),
    }
    writer.write(out, schema, [values])
    return out


def pipe(dataset_dir: str, *sources: object, **plan: object) -> forebay.Pipeline:
    plan = {"global_batch_size": 4, "seed": 3, **plan}
    return forebay.Pipeline(
        forebay.Plan(forebay.Dataset(dataset_dir), **plan), *sources, forebay.Fields("label")
    )


@pytest.mark.parametrize("plan", PLANS, ids=["wrap", "partial"])
@pytest.mark.parametrize("dtype", [forebay.DType.UINT8, forebay.DType.FLOAT32])
def test_pixels_are_normalised_as_from_python(dataset_dir: str, dtype: object, plan: dict) -> None:
    image = forebay.Image(pixels=forebay.Pixels(channels=1, dtype=dtype))
    p = pipe(dataset_dir, image, **plan).transform(forebay.Normalize((0.13,), (0.31,)))
    (b, *_) = both(p.to_torch("cuda:0"), stages=1)
    assert b["image"].dtype == torch.float32 and b["image"].shape == (len(b["row"]), 1, 16, 12)


@pytest.mark.parametrize("plan", PLANS, ids=["wrap", "partial"])
def test_batches_without_a_stage_are_made_ahead_too(dataset_dir: str, plan: dict) -> None:
    image = forebay.Image(pixels=forebay.Pixels(channels=1))
    for source in (image, forebay.Tensor("x")):
        p = pipe(dataset_dir, source, **plan).to_torch("cuda:0")
        both(p, stages=0)


@pytest.mark.parametrize("plan", PLANS, ids=["wrap", "partial"])
def test_kernels_run_on_tensor_batches(dataset_dir: str, plan: dict) -> None:
    p = pipe(dataset_dir, forebay.Tensor("x"), **plan)
    p = p.kernel(
        K.Kernel(
            "forebay.kernels.image:pixel_normalize",
            args={
                "x": K.In("x"),
                "out": K.Out("y", forebay.DType.FLOAT32, K.like("x")),
                "mean": np.full(3, 0.5, np.float32),
                "istd": np.full(3, 2.0, np.float32),
                "C": K.dim("x", 1),
                "HW": K.dim("x", 2),
                "SCALE": 1.0,
            },
            grid=(K.dim("x", 0) * K.dim("x", 1), 1),
            constexprs={"BLOCK": 1024},
        )
    )
    for b in both(p.to_torch("cuda:0"), stages=1):
        torch.testing.assert_close(b["y"], (b["x"] - 0.5) * 2)


@pytest.mark.parametrize("plan", [{}, {"last": forebay.Last.PARTIAL}], ids=["wrap", "partial"])
@pytest.mark.parametrize("packing", [None, forebay.DocumentPacking(pad_id=7)])
@pytest.mark.parametrize("int64", [True, False])
def test_token_companions_match_the_hosts(
    tmp_path: Path, packing: object, plan: dict, int64: bool
) -> None:
    ids = _stream(4000, 0).astype(np.uint16)
    _megatron(tmp_path / "a", ids, [100] * 40)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    p = _tokens(
        forebay.Plan(ix.dataset, global_batch_size=7, seed=1, **plan),
        63,
        packing=packing,
        loss_mask=True,
        documents=forebay.Documents(cu_seqlens=True, segment_ids=True, position_ids=True),
    )
    gpu = p.to_torch("cuda:0")
    assert gpu._native_ahead() == 2
    got = [b for e in (0, 1) for _, b in gpu.epoch(e)]
    want = [b for e in (0, 1) for _, b in p.to_numpy().epoch(e)]
    assert len(got) == len(want) > 0
    for g, w in zip(got, want):
        assert g.keys() == w.keys()
        n = len(g["row"])
        assert int(g["cu_seqlens"][-1]) == n * 63
        assert int(g["cu_seqlens"].diff().max()) == g["max_seqlen"]
        for k in g:
            v = g[k].cpu().numpy() if isinstance(g[k], torch.Tensor) else g[k]
            np.testing.assert_array_equal(v, w[k], err_msg=k)
