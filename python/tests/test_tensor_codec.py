"""Compressed tensor columns: `writer.Tensor(codec=Codec.FBZC)` read by `forebay.Tensor`, on the CPU
and the GPU."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.kinds import Kind, kinds
from forebay.options import BlobFilter, Codec, Decompress, DType

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)

ROWS = 20


def _ramp(i: int) -> np.ndarray:
    return np.arange(48, dtype=np.float32).reshape(4, 12) * 0.25 + i


def _ragged(i: int) -> np.ndarray:
    return np.full((1 + i % 5, 3), i, np.int16)


def _write(out: Path, codec: Codec) -> str:
    schema = {
        "fixed": writer.Tensor(DType.FLOAT32, (4, 12), codec=codec),
        "rag": writer.Tensor(DType.INT16, (None, 3), codec=codec),
        "bytes": writer.Tensor(DType.UINT8, (6,), codec=codec),
    }
    batch = {
        "fixed": [_ramp(i) for i in range(ROWS)],
        "rag": [_ragged(i) for i in range(ROWS)],
        "bytes": [np.full(6, i, np.uint8) for i in range(ROWS)],
    }
    writer.write(str(out), schema, [batch])
    return str(out)


def _pipe(uri: str, decompress: Decompress = Decompress.AUTO) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri), global_batch_size=10, seed=3, shuffle=forebay.Shuffle.NONE
    )
    return forebay.Pipeline(
        plan,
        forebay.Tensor("fixed", decompress=decompress),
        forebay.Tensor("rag", pad=5, decompress=decompress),
        forebay.Tensor("bytes", decompress=decompress),
    )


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
    ks = kinds(forebay.Dataset(_write(tmp_path / "ds", Codec.FBZC)))
    assert ks["fixed"] == Kind(Codec.FBZC, dtype=DType.FLOAT32, shape=(4, 12))
    assert ks["rag"] == Kind(Codec.FBZC, dtype=DType.INT16, shape=(None, 3))


def test_a_ragged_first_axis_round_trips_through_the_manifest(tmp_path: Path) -> None:
    from forebay import _forebay

    uri = _write(tmp_path / "ds", Codec.RAW)
    want = {
        "fixed": Kind(Codec.RAW, dtype=DType.FLOAT32, shape=(4, 12)),
        "rag": Kind(Codec.RAW, dtype=DType.INT16, shape=(None, 3)),
        "bytes": Kind(Codec.RAW, dtype=DType.UINT8, shape=(6,)),
    }
    assert kinds(forebay.Dataset(uri)) == want
    rust = _forebay.manifest_kinds(f"{uri}/_forebay")
    assert rust == {
        c: (k.codec.value, k.dtype.value if k.dtype else None, list(k.shape or []))
        for c, k in want.items()
    }
    # (a correction recorded with set_kinds is a ragged kind for both readers too)
    forebay.kinds.set_kinds(
        forebay.Dataset(uri), {"bytes": Kind(Codec.RAW, dtype=DType.UINT8, shape=(None,))}
    )
    assert kinds(forebay.Dataset(uri))["bytes"].shape == (None,)
    assert _forebay.manifest_kinds(f"{uri}/_forebay")["bytes"] == ("raw", "uint8", [None])


def test_an_axis_past_the_first_varies_with_its_lengths_recorded(tmp_path: Path) -> None:
    """The writer stores each value at its shape and records its lengths on the varying axes; read
    by rows, such a column has no batch shape and is refused, naming the plans that batch one shape
    per step."""
    assert Kind(Codec.RAW, dtype=DType.FLOAT32, shape=(16, None)).shape == (16, None)
    values = [np.zeros((16, n), np.float32) for n in (2, 5, 3)]
    writer.write(
        str(tmp_path / "ds"), {"v": writer.Tensor(DType.FLOAT32, (16, None))}, [{"v": values}]
    )
    ds = forebay.Dataset(str(tmp_path / "ds"))
    assert forebay.attributes(ds)[forebay.keys.dim_of("v", 1)].tolist() == [2, 5, 3]
    assert forebay.kinds.kinds(ds)["v"].shape == (16, None)
    with pytest.raises(ValueError, match=r"varies past its first axis"):
        forebay.Pipeline(forebay.Plan(ds), forebay.Tensor("v"))


@pytest.mark.parametrize("codec", [Codec.JPEG, Codec.NPY])
def test_other_codecs_are_refused(codec: Codec) -> None:
    with pytest.raises(ValueError):
        writer.Tensor(DType.FLOAT32, (2,), codec=codec)


def test_compressed_tensors_round_trip_on_the_cpu(tmp_path: Path) -> None:
    raw = _pipe(_write(tmp_path / "raw", Codec.RAW)).to_numpy()
    packed = _pipe(_write(tmp_path / "fbzc", Codec.FBZC)).to_numpy()
    for step in range(4):
        a, b = next(raw.steps()), next(packed.steps())
        _check(b[1])
        for k in ("fixed", "rag", "rag_len", "bytes", "row"):
            assert np.array_equal(a[1][k], b[1][k]), k


@gpu
@pytest.mark.parametrize("decompress", [Decompress.AUTO, Decompress.GPU, Decompress.CPU])
def test_compressed_tensors_round_trip_on_the_gpu(tmp_path: Path, decompress: Decompress) -> None:
    torch = pytest.importorskip("torch")
    raw = _pipe(_write(tmp_path / "raw", Codec.RAW)).to_torch("cuda").steps()
    packed = _pipe(_write(tmp_path / "fbzc", Codec.FBZC), decompress).to_torch("cuda").steps()
    for step in range(4):
        _, a = next(raw)
        _, b = next(packed)
        assert b["fixed"].is_cuda
        for k in ("fixed", "rag", "rag_len", "bytes"):
            assert torch.equal(a[k], b[k]), k
        _check({k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()})


def test_the_gpu_needs_a_cuda_pipeline(tmp_path: Path) -> None:
    uri = _write(tmp_path / "fbzc", Codec.FBZC)
    with pytest.raises(RuntimeError, match="CUDA"):
        next(_pipe(uri, Decompress.GPU).to_numpy().steps())
    _, b = next(_pipe(uri, Decompress.AUTO).to_numpy().steps())
    _check(b)


def _big(i: int) -> np.ndarray:
    """A compressible (96, 128) array of 48 KiB (two zstd chunks), different per row."""
    x = np.arange(128, dtype=np.float32) * 0.125
    return (np.sin(np.arange(96, dtype=np.float32))[:, None] * 0.01 + x[None, :] + i).astype(
        np.float32
    )


def _big_ragged(i: int) -> np.ndarray:
    return (np.arange((1 + i % 7) * 4000, dtype=np.float32) * 0.5 + i).reshape(-1, 4000)


@gpu
@pytest.mark.parametrize(
    ("decompress", "pinned_mb"),
    [(Decompress.GPU, None), (Decompress.CPU, None), (Decompress.CPU, 0), (Decompress.CPU, 0.1)],
)
def test_multi_chunk_and_ragged_items_decode_the_same_on_the_gpu(
    tmp_path: Path, decompress: Decompress, pinned_mb: float | None
) -> None:
    # (CPU decode into pinned staging: all (default), none (0), or part, rest pageable (0.1 MiB))
    torch = pytest.importorskip("torch")
    n = 40
    schema_raw = {
        "big": writer.Tensor(DType.FLOAT32, (96, 128)),
        "rag": writer.Tensor(DType.FLOAT32, (None, 4000)),
        "u8": writer.Tensor(DType.UINT8, (30001,)),
    }
    schema_z = {
        "big": writer.Tensor(DType.FLOAT32, (96, 128), codec=Codec.FBZC),
        "rag": writer.Tensor(DType.FLOAT32, (None, 4000), codec=Codec.FBZC),
        "u8": writer.Tensor(DType.UINT8, (30001,), codec=Codec.FBZC),
    }
    batch = {
        "big": [_big(i) for i in range(n)],
        "rag": [_big_ragged(i) for i in range(n)],
        "u8": [np.full(30001, i, np.uint8) for i in range(n)],
    }
    writer.write(str(tmp_path / "raw"), schema_raw, [batch])
    writer.write(str(tmp_path / "z"), schema_z, [batch])

    def pipe(name: str, dec: Decompress) -> forebay.Pipeline:
        plan = forebay.Plan(forebay.Dataset(str(tmp_path / name)), global_batch_size=16, seed=5)
        tuning = forebay.Tuning(tensor=forebay.tuning.Tensor(pinned_mb=pinned_mb))
        return forebay.Pipeline(
            plan,
            forebay.Tensor("big", decompress=dec),
            forebay.Tensor("rag", pad=7, decompress=dec),
            forebay.Tensor("u8", decompress=dec),
        ).to_torch("cuda", tuning=tuning)

    raw, packed = pipe("raw", Decompress.AUTO).steps(), pipe("z", decompress).steps()
    for _ in range(6):
        _, a = next(raw)
        _, b = next(packed)
        assert b["failures"] == 0
        for k in ("big", "rag", "rag_len", "u8"):
            assert torch.equal(a[k], b[k]), k


@gpu
def test_compressed_tensors_round_trip_in_a_window_plan_on_the_gpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    uri = _write(tmp_path / "fbzc", Codec.FBZC)

    def run(dec: Decompress) -> dict:
        plan = forebay.Plan(
            forebay.Dataset(uri),
            global_batch_size=10,
            seed=3,
            shuffle=forebay.StorageWindow(reuse=1, block_mb=1),
        )
        pipe = forebay.Pipeline(
            plan,
            forebay.Tensor("fixed", decompress=dec),
            forebay.Tensor("rag", pad=5, decompress=dec),
            forebay.Tensor("bytes", decompress=dec),
        ).to_torch("cuda")
        _, b = next(pipe.steps())
        return b

    a, b = run(Decompress.CPU), run(Decompress.GPU)
    for k in ("fixed", "rag", "rag_len", "bytes", "row"):
        assert torch.equal(torch.as_tensor(a[k]), torch.as_tensor(b[k])), k
    _check({k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()})


def test_compressed_tensors_round_trip_in_a_window_plan(tmp_path: Path) -> None:
    uri = _write(tmp_path / "fbzc", Codec.FBZC)
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=10,
        seed=3,
        shuffle=forebay.StorageWindow(reuse=1, block_mb=1),
    )
    pipe = forebay.Pipeline(
        plan, forebay.Tensor("fixed"), forebay.Tensor("rag", pad=5), forebay.Tensor("bytes")
    ).to_numpy()
    _, b = next(pipe.steps())
    _check(b)


def test_compressible_data_is_stored_smaller(tmp_path: Path) -> None:
    data = [
        np.zeros((64, 64), np.float32) + (np.arange(64, dtype=np.float32) * 0.5) for _ in range(8)
    ]
    sizes = {}
    for codec in (Codec.RAW, Codec.FBZC):
        out = tmp_path / codec.value
        writer.write(
            str(out), {"t": writer.Tensor(DType.FLOAT32, (64, 64), codec=codec)}, [{"t": data}]
        )
        sizes[codec] = sum(
            p.stat().st_size
            for p in out.rglob("*")
            if p.is_file() and p.suffix != ".json" and "_forebay" not in p.parts
        )
    print("raw", sizes[Codec.RAW], "fbzc", sizes[Codec.FBZC])
    assert sizes[Codec.FBZC] * 4 < sizes[Codec.RAW]


#: The rows a batch of the corrupt dataset's 8 rows delivers: 1, 3, 4, 6 and 7 fail.
REPLACED = [0, 2, 2, 5, 5, 5, 0, 0]


def _corrupt_dataset(tmp_path: Path, shape: tuple[int, ...]) -> tuple[str, list[np.ndarray]]:
    n = int(np.prod(shape))
    good = [np.arange(n, dtype=np.float32).reshape(shape) * 0.5 + i + 1 for i in range(8)]
    blobs = [writer.encode_blob(a, filter=BlobFilter.SHUFFLE) for a in good]
    # The wrong size.
    blobs[1] = writer.encode_blob(np.ones(n - 1, np.float32), filter=BlobFilter.SHUFFLE)
    # Cut short.
    blobs[3] = blobs[3][: len(blobs[3]) // 2]
    blobs[4] = b"not an fbzc blob at all, but long enough"
    cut = bytearray(blobs[6])
    frame0 = 32 + 4 * int.from_bytes(cut[12:16], "little")
    # A damaged zstd frame: its magic.
    cut[frame0] ^= 0xFF
    blobs[6] = bytes(cut)
    damaged = bytearray(blobs[7])
    # A damaged frame header or block header.
    damaged[frame0 + 6] ^= 0x80
    blobs[7] = bytes(damaged)
    out = str(tmp_path / "ds")
    writer.write(
        out,
        {"t": writer.Blob()},
        [{"t": blobs}],
        kinds={"t": Kind(Codec.FBZC, dtype=DType.FLOAT32, shape=shape)},
    )
    return out, good


@pytest.mark.parametrize("shape", [(8,), (96, 128)])
def test_corrupt_and_wrong_size_blobs_are_failures(tmp_path: Path, shape: tuple[int, ...]) -> None:
    out, good = _corrupt_dataset(tmp_path, shape)
    plan = forebay.Plan(
        forebay.Dataset(out), global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE
    )
    pipe = forebay.Pipeline(plan, forebay.Tensor("t")).to_numpy(max_failures=10)
    _, b = next(pipe.steps())
    bad = (1, 3, 4, 6, 7)
    assert b["failures"] == len(bad)
    # (a failed row is replaced, whole, by the batch's next row that decoded, wrapping around)
    assert b["row"].tolist() == REPLACED
    for slot, row in enumerate(REPLACED):
        assert np.array_equal(b["t"][slot], good[row]), slot


@gpu
@pytest.mark.parametrize("shape", [(8,), (96, 128)])
def test_corrupt_and_wrong_size_blobs_are_failures_on_the_gpu(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    torch = pytest.importorskip("torch")
    out, good = _corrupt_dataset(tmp_path, shape)
    plan = forebay.Plan(
        forebay.Dataset(out), global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE
    )
    cpu, gpu_ = (
        forebay.Pipeline(plan, forebay.Tensor("t", decompress=d)).to_torch("cuda", max_failures=10)
        for d in (Decompress.CPU, Decompress.GPU)
    )
    _, a = next(cpu.steps())
    _, b = next(gpu_.steps())
    assert b["failures"] == a["failures"] == 5
    assert torch.equal(a["t"], b["t"])
    assert b["row"].tolist() == a["row"].tolist() == REPLACED
    for slot, row in enumerate(REPLACED):
        assert np.array_equal(b["t"][slot].cpu().numpy(), good[row]), slot
    # a lane that met corrupt blobs keeps decoding the next batch
    _, c = next(
        forebay.Pipeline(plan, forebay.Tensor("t", decompress=Decompress.GPU))
        .to_torch("cuda", max_failures=10)
        .steps()
    )
    assert torch.equal(a["t"], c["t"])


def test_a_compressed_tensor_after_video_is_refused(tmp_path: Path) -> None:
    uri = _write(tmp_path / "ds", Codec.FBZC)
    plan = forebay.Plan(
        forebay.Dataset(uri), global_batch_size=2, seed=0, units=forebay.Clips(frames=2)
    )
    pipe = forebay.Pipeline(plan, forebay.Video("bytes"), forebay.Tensor("fixed"))
    with pytest.raises(ValueError, match="stored compressed"):
        pipe._feats_arg(pipe._video)
