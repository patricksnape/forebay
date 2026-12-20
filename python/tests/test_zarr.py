"""Windows over a Zarr v3 array: forebay.index.zarr and Pipeline.windows against xarray's (dask) selection, chunk
reads shared by overlapping windows and reused through the decoded pool, codecs refused at index time, and a corrupt
chunk replacing its windows whole. Skipped without zarr, numcodecs, xarray and dask."""

from __future__ import annotations

import collections
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay

zarr = pytest.importorskip("zarr")
xr = pytest.importorskip("xarray")
pytest.importorskip("dask")
pytest.importorskip("numcodecs")

SHAPE = (40, 33, 30)
CHUNKS = (8, 16, 16)
WINDOW = forebay.Window(dims={"time": 8, "lat": 10, "lon": 12}, stride={"time": 4, "lat": 5, "lon": 6})


def _values() -> np.ndarray:
    rng = np.random.default_rng(0)
    v = rng.standard_normal(SHAPE).astype(np.float32)
    v[:8, :16, 16:] = 0  # (one whole chunk at the fill value: zarr does not store it)
    return v


def _store(tmp_path: Path, compressor: Any = None, dtype: str = "float32") -> str:
    """A store with one array `t2m` (time, lat, lon), written by zarr (chunks of CHUNKS, the edges partial)."""
    path = str(tmp_path / "store.zarr")
    kw = {} if compressor is None else {"compressors": compressor}
    root = zarr.open_group(path, mode="w", zarr_format=3)
    a = root.create_array("t2m", shape=SHAPE, chunks=CHUNKS, dtype=dtype, fill_value=0,
                          dimension_names=("time", "lat", "lon"), **kw)
    a[:] = _values().astype(dtype)
    return path


def _codecs() -> dict[str, Any]:
    from zarr.codecs import BloscCodec, ZstdCodec

    return {"zstd": ZstdCodec(level=3), "blosc-lz4-shuffle": BloscCodec(cname="lz4", shuffle="shuffle"),
            "blosc-zstd": BloscCodec(cname="zstd", shuffle="noshuffle"),
            "blosc-lz4-int16": BloscCodec(cname="lz4", shuffle="shuffle", typesize=2)}


def _pipe(ds: forebay.Dataset, batch: int = 8, pool_mb: int = 0, **plan: Any) -> forebay.Pipeline:
    tuning = forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=pool_mb)) if pool_mb else None
    p = forebay.Pipeline(forebay.Plan(ds, global_batch_size=batch, seed=0, **plan), forebay.Tensor("t2m"),
                         forebay.Fields("time", "lat", "lon"))
    return p.to_numpy(tuning=tuning)


@pytest.mark.parametrize("codec", list(_codecs()))
def test_windows_equal_xarray_selection(tmp_path: Path, codec: str) -> None:
    """Every window of an epoch equals xarray's (dask) isel of its origin; each window once."""
    dtype = "int16" if codec.endswith("int16") else "float32"
    store = _store(tmp_path, _codecs()[codec], dtype)
    ix = forebay.index.zarr(str(tmp_path / "w"), store, "t2m", WINDOW)
    counts = [(n - s) // st + 1 for n, s, st in zip(SHAPE, (8, 10, 12), (4, 5, 6))]
    assert ix.rows == int(np.prod(counts))
    ref = xr.open_zarr(store, chunks={}, consolidated=False)["t2m"]
    seen: collections.Counter[int] = collections.Counter()
    for _, b in _pipe(ix.dataset, last=forebay.Last.PARTIAL).epoch(0):
        assert b["t2m"].dtype == np.dtype(dtype)
        for i, r in enumerate(b["row"].tolist()):
            seen[r] += 1
            t, la, lo = int(b["time"][i]), int(b["lat"][i]), int(b["lon"][i])
            want = ref.isel(time=slice(t, t + 8), lat=slice(la, la + 10), lon=slice(lo, lo + 12)).values
            np.testing.assert_array_equal(b["t2m"][i], want)
    assert sorted(seen) == list(range(ix.rows)) and set(seen.values()) == {1}


def _counters(pipe: forebay.Pipeline, steps: int) -> dict[str, int]:
    it = pipe.steps()
    for _ in range(steps):
        next(it)
    c = dict(pipe._state["stats"]["lanes"][0].counters())
    it.close()
    return c


def test_overlapping_windows_share_reads_and_the_pool_reuses_chunks(tmp_path: Path) -> None:
    """Chunks a step's windows share are read once; with a pool, chunks read for earlier steps are not read again;
    and the windows are the same either way."""
    store = _store(tmp_path, _codecs()["zstd"])
    ix = forebay.index.zarr(str(tmp_path / "w"), store, "t2m", WINDOW)
    off = _counters(_pipe(ix.dataset), 40)
    on = _counters(_pipe(ix.dataset, pool_mb=64), 40)
    assert min(off["windows"], on["windows"]) >= 40 * 8  # (and the steps read ahead)
    assert off["window_chunks"] > off["step_chunks"]  # (overlapping windows share chunks within a step)
    assert off["step_chunks"] == off["chunk_reads"] + off["chunks_missing"]
    assert on["pool_hits"] > 0 and on["chunk_reads"] / on["windows"] < off["chunk_reads"] / off["windows"]
    assert on["chunk_reads"] + on["pool_hits"] + on["chunks_missing"] == on["step_chunks"]
    a = [b["t2m"] for _, (_, b) in zip(range(5), _pipe(ix.dataset).steps())]
    b = [b["t2m"] for _, (_, b) in zip(range(5), _pipe(ix.dataset, pool_mb=64).steps())]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_resume_and_batch_at_give_the_same_windows(tmp_path: Path) -> None:
    store = _store(tmp_path)
    ix = forebay.index.zarr(str(tmp_path / "w"), store, "t2m", WINDOW)
    pipe = _pipe(ix.dataset)
    it = pipe.steps()
    for _ in range(3):
        next(it)
    state = pipe.state_dict()
    want = next(it)[1]
    it.close()
    again = _pipe(ix.dataset)
    again.load_state_dict(state)
    got = next(again.steps())[1]
    np.testing.assert_array_equal(got["row"], want["row"])
    np.testing.assert_array_equal(got["t2m"], want["t2m"])
    at = _pipe(ix.dataset).batch_at(3)
    np.testing.assert_array_equal(at["t2m"], want["t2m"])


def test_codecs_the_lane_does_not_decode_are_refused_at_index_time(tmp_path: Path) -> None:
    from zarr.codecs import BloscCodec, GzipCodec

    for codec, why in ((GzipCodec(), "'gzip' is not supported"),
                       (BloscCodec(cname="blosclz"), "cname 'blosclz'"),
                       (BloscCodec(cname="lz4", shuffle="bitshuffle"), "shuffle 'bitshuffle'")):
        store = _store(tmp_path, codec)
        with pytest.raises(ValueError, match=why):
            forebay.index.zarr(str(tmp_path / "w"), store, "t2m", WINDOW)
    with pytest.raises(ValueError, match="not a dimension"):
        forebay.index.zarr(str(tmp_path / "w"), _store(tmp_path), "t2m", forebay.Window(dims={"depth": 2}))


@pytest.mark.filterwarnings("ignore:forebay. .* sample")
def test_a_corrupt_chunk_replaces_its_windows_whole(tmp_path: Path) -> None:
    store = _store(tmp_path, _codecs()["zstd"])
    ix = forebay.index.zarr(str(tmp_path / "w"), store, "t2m", forebay.Window(dims={"time": 8, "lat": 16,
                                                                                    "lon": 16}))
    chunk = Path(store) / "t2m" / "c" / "1" / "0" / "0"
    chunk.write_bytes(b"\0" * chunk.stat().st_size)
    failures = 0
    for _, b in _pipe(ix.dataset, batch=4).epoch(0):
        failures += int(b["failures"])
        for i in range(len(b["row"])):
            t, la, lo = int(b["time"][i]), int(b["lat"][i]), int(b["lon"][i])
            assert (t, la, lo) != (8, 0, 0)  # (the window on the corrupt chunk is never delivered)
            want = _values()[t:t + 8, la:la + 16, lo:lo + 16]
            np.testing.assert_array_equal(b["t2m"][i], want)
    assert failures == 1


@pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1")
@pytest.mark.filterwarnings("ignore:forebay. .* sample")
@pytest.mark.parametrize("pinned_mb", [None, 0])
def test_windows_on_the_gpu_equal_the_cpu_lanes_whatever_pinned_memory_holds(tmp_path: Path,
                                                                             pinned_mb: float | None) -> None:
    # (default staging: windows cut into pinned memory; 0: none fits, every step goes through pageable memory)
    store = _store(tmp_path, _codecs()["zstd"])
    ix = forebay.index.zarr(str(tmp_path / "w"), store, "t2m", WINDOW)
    chunk = Path(store) / "t2m" / "c" / "1" / "0" / "0"
    chunk.write_bytes(b"\0" * chunk.stat().st_size)  # (its windows are replaced whole)
    plan = forebay.Plan(ix.dataset, global_batch_size=8, seed=0)
    cpu = list(forebay.Pipeline(plan, forebay.Tensor("t2m")).to_numpy().epoch(0))
    tuning = forebay.Tuning(python=forebay.tuning.Python(pinned_mb=pinned_mb))
    gpu = list(forebay.Pipeline(plan, forebay.Tensor("t2m")).to_torch("cuda:0", tuning=tuning).epoch(0))
    assert len(gpu) == len(cpu)
    for (_, x), (_, y) in zip(cpu, gpu):
        assert y["t2m"].is_cuda and y["t2m"].dtype.itemsize == 4
        np.testing.assert_array_equal(y["t2m"].cpu().numpy(), x["t2m"])
        np.testing.assert_array_equal(np.asarray(y["row"]), np.asarray(x["row"]))
