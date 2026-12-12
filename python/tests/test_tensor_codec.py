"""Compressed tensor columns: `writer.Tensor(codec=Codec.FBZC)` read by `Pipeline.tensor`, on the CPU and the GPU."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.kinds import Kind, kinds
from forebay.options import BlobFilter, Codec, DType

gpu = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1")

ROWS = 20


def _ramp(i: int) -> np.ndarray:
    return (np.arange(48, dtype=np.float32).reshape(4, 12) * 0.25 + i)


def _ragged(i: int) -> np.ndarray:
    return np.full((1 + i % 5, 3), i, np.int16)


def _write(out: Path, codec: Codec) -> str:
    schema = {"fixed": writer.Tensor(DType.FLOAT32, (4, 12), codec),
              "rag": writer.Tensor(DType.INT16, (None, 3), codec),
              "bytes": writer.Tensor(DType.UINT8, (6,), codec)}
    batch = {"fixed": [_ramp(i) for i in range(ROWS)], "rag": [_ragged(i) for i in range(ROWS)],
             "bytes": [np.full(6, i, np.uint8) for i in range(ROWS)]}
    writer.write(str(out), schema, [batch])
    return str(out)


def _pipe(uri: str) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=10, seed=3, shuffle=forebay.Shuffle.NONE)
    return (forebay.Pipeline(plan).tensor("fixed", DType.FLOAT32, (4, 12))
            .tensor("rag", DType.INT16, (5, 3), ragged=True).tensor("bytes", DType.UINT8, (6,)))


def _check(b: dict) -> None:
    rows = np.asarray(b["row"])
    assert b["failures"] == 0
    for k, row in enumerate(rows):
        assert np.array_equal(np.asarray(b["fixed"][k]), _ramp(int(row)))
        n = 1 + int(row) % 5
        assert int(np.asarray(b["rag_len"])[k]) == n
        got = np.asarray(b["rag"][k])
        assert np.array_equal(got[:n], _ragged(int(row))) and not got[n:].any()
        assert (np.asarray(b["bytes"][k]) == row).all()


def test_the_kind_records_the_codec(tmp_path: Path) -> None:
    ks = kinds(_write(tmp_path / "ds", Codec.FBZC))
    assert ks["fixed"] == Kind(Codec.FBZC, dtype=DType.FLOAT32, shape=(4, 12))
    assert ks["rag"].codec is Codec.FBZC and ks["rag"].shape is None


@pytest.mark.parametrize("codec", [Codec.JPEG, Codec.NPY])
def test_other_codecs_are_refused(codec: Codec) -> None:
    with pytest.raises(ValueError):
        writer.Tensor(DType.FLOAT32, (2,), codec)


def test_compressed_tensors_round_trip_on_the_cpu(tmp_path: Path) -> None:
    raw = _pipe(_write(tmp_path / "raw", Codec.RAW)).to_numpy()
    packed = _pipe(_write(tmp_path / "fbzc", Codec.FBZC)).to_numpy()
    for step in range(4):
        a, b = next(iter(raw)), next(iter(packed))
        _check(b[1])
        for k in ("fixed", "rag", "rag_len", "bytes", "row"):
            assert np.array_equal(a[1][k], b[1][k]), k


@gpu
def test_compressed_tensors_round_trip_on_the_gpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    raw = iter(_pipe(_write(tmp_path / "raw", Codec.RAW)).to_torch("cuda"))
    packed = iter(_pipe(_write(tmp_path / "fbzc", Codec.FBZC)).to_torch("cuda"))
    for step in range(4):
        _, a = next(raw)
        _, b = next(packed)
        assert b["fixed"].is_cuda
        for k in ("fixed", "rag", "rag_len", "bytes"):
            assert torch.equal(a[k], b[k]), k
        _check({k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()})


def test_compressed_tensors_round_trip_in_a_window_plan(tmp_path: Path) -> None:
    uri = _write(tmp_path / "fbzc", Codec.FBZC)
    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=10, seed=3,
                        window=forebay.StorageWindow(reuse=1, block_mb=1))
    pipe = (forebay.Pipeline(plan).tensor("fixed", DType.FLOAT32, (4, 12))
            .tensor("rag", DType.INT16, (5, 3), ragged=True).tensor("bytes", DType.UINT8, (6,)).to_numpy())
    _, b = next(iter(pipe))
    _check(b)


def test_compressible_data_is_stored_smaller(tmp_path: Path) -> None:
    data = [np.zeros((64, 64), np.float32) + (np.arange(64, dtype=np.float32) * 0.5) for _ in range(8)]
    sizes = {}
    for codec in (Codec.RAW, Codec.FBZC):
        out = tmp_path / codec.value
        writer.write(str(out), {"t": writer.Tensor(DType.FLOAT32, (64, 64), codec)}, [{"t": data}])
        sizes[codec] = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and p.suffix != ".json"
                           and "_forebay" not in p.parts)
    print("raw", sizes[Codec.RAW], "fbzc", sizes[Codec.FBZC])
    assert sizes[Codec.FBZC] * 4 < sizes[Codec.RAW]


def test_corrupt_and_wrong_size_blobs_are_failures(tmp_path: Path) -> None:
    good = [np.full(8, i + 1, np.float32) for i in range(6)]
    blobs = [writer.encode_blob(a, BlobFilter.SHUFFLE) for a in good]
    blobs[1] = writer.encode_blob(np.ones(7, np.float32), BlobFilter.SHUFFLE)  # (the wrong size)
    blobs[3] = blobs[3][: len(blobs[3]) // 2]  # (cut short)
    blobs[4] = b"not an fbzc blob at all, but long enough"
    out = str(tmp_path / "ds")
    writer.write(out, {"t": writer.Blob()}, [{"t": blobs}],
                 kinds={"t": Kind(Codec.FBZC, dtype=DType.FLOAT32, shape=(8,))})
    plan = forebay.Plan(forebay.Dataset(out), global_batch_size=6, seed=0, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan).tensor("t", DType.FLOAT32, (8,)).to_numpy(max_failures=10)
    _, b = next(iter(pipe))
    assert b["failures"] == 3
    for row in range(6):
        want = np.zeros(8, np.float32) if row in (1, 3, 4) else good[row]
        assert np.array_equal(b["t"][row], want), row


def test_a_compressed_tensor_after_video_is_refused(tmp_path: Path) -> None:
    uri = _write(tmp_path / "ds", Codec.FBZC)
    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=2, seed=0)
    pipe = forebay.Pipeline(plan).video(frames=2).tensor("fixed", DType.FLOAT32, (4, 12))
    with pytest.raises(ValueError, match="stored compressed"):
        pipe._feats_arg(pipe._video)
