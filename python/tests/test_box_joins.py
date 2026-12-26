"""The box engine joins the other sources of its unit through the one coordinator: patches beside
their volume's tensor and raw byte columns, and a grid's windows with their origins, with the
dataset fields of each box's row. Each joined output is checked against its source decoded alone,
slot by slot; failed boxes are replaced in every source at once, on the host and on the GPU (the box
engine's chunks decompressed on the CPU or with nvCOMP).

Volume r is a 12^3 image of value r (int16) with a label of r % 3 at every odd voxel, beside a
tensor `meta` of (r, -r) and a blob `note` of b"vol r"."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.kinds import Kind

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

VOLUMES = 10
SIZE = (6, 6, 6)
#: The volumes whose boxes fail (injected decode faults).
BAD = (3, 7)


@pytest.fixture(scope="module")
def vols(tmp_path_factory: pytest.TempPathFactory) -> str:
    from forebay.ingest._volumes import encode_case

    d = str(tmp_path_factory.mktemp("box-joins") / "vols")
    blobs = [
        encode_case(
            np.full((12, 12, 12), r, np.int16),
            ((np.arange(12**3) % 2) * (r % 3)).reshape(12, 12, 12).astype(np.uint8),
            chunk=4,
            frame_kb=16,
        )
        for r in range(VOLUMES)
    ]
    writer.write(
        d,
        {
            "image": writer.Blob(),
            "label": writer.Blob(),
            "patch_index": writer.Blob(),
            "meta": writer.Tensor(forebay.DType.INT32, (2,)),
            "note": writer.Blob(),
            "label_max": np.int32,
        },
        [
            {
                "image": [b[0] for b in blobs],
                "label": [b[1] for b in blobs],
                "patch_index": [b[2] for b in blobs],
                "meta": [np.array([r, -r], np.int32) for r in range(VOLUMES)],
                "note": [f"vol {r}".encode() for r in range(VOLUMES)],
                "label_max": [r % 3 for r in range(VOLUMES)],
            }
        ],
        group_rows=1,
        kinds={"image": Kind(forebay.Codec.VOLUME), "label": Kind(forebay.Codec.VOLUME)},
    )
    return d


def _host(v: Any) -> np.ndarray:
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v)


def _patches(
    ds: str,
    *sources: Any,
    decompress: forebay.On = forebay.On.CPU,
    batch: int = 4,
    **plan: Any,
) -> forebay.Pipeline:
    """Boxes of the volumes (half centred on the foreground), and `sources` beside them."""
    units = forebay.Patches(SIZE, per_row=2, at=forebay.Foreground("label", fraction=0.5))
    p = forebay.Plan(forebay.Dataset(ds), global_batch_size=batch, seed=3, units=units, **plan)
    return forebay.Pipeline(
        p,
        forebay.Tensor("image", role=forebay.Role.IMAGE, decompress=decompress),
        forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
        *sources,
    )


def _out(p: forebay.Pipeline, device: str) -> forebay.Pipeline:
    return p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")


def _steps(p: forebay.Pipeline, n: int | None = None) -> list[tuple[int, dict[str, np.ndarray]]]:
    """Epoch 0 (or its first `n` steps), every entry on the host."""
    out = []
    for step, b in p.epoch(0):
        out.append(
            (
                step,
                {
                    k: (v if k == "note" or isinstance(v, (int, list)) else _host(v))
                    for k, v in b.items()
                },
            )
        )
        if n is not None and len(out) == n:
            break
    return out


def _check_rows(b: dict[str, Any]) -> None:
    """Every joined output of slot i is its row's, as each source holds it alone."""
    rows = b["row"]
    # A box of volume r: all r.
    np.testing.assert_array_equal(b["image"][:, 0, 0, 0, 0], rows)
    np.testing.assert_array_equal(b["meta"], np.stack([rows, -rows], 1))
    assert b["note"] == [f"vol {r}".encode() for r in rows.tolist()]
    np.testing.assert_array_equal(b["label_max"], rows % 3)


CASES = [
    ("cpu", forebay.On.CPU),
    pytest.param("cuda", forebay.On.CPU, marks=gpu),
    pytest.param("cuda", forebay.On.GPU, marks=gpu),
]


@pytest.mark.parametrize(("device", "decompress"), CASES)
def test_patches_join_their_rows_tensor_and_bytes(
    vols: str, device: str, decompress: forebay.On
) -> None:
    """Patches beside their volume's tensor and raw byte columns join natively: the patches are the
    ones the box engine delivers alone (same boxes, same voxels), and every other output is the
    box's row's."""
    forebay._forebay.inject_failures(decode_rows=[])
    alone = _steps(_out(_patches(vols, forebay.Fields("label_max"), decompress=decompress), device))
    joined = _steps(
        _out(
            _patches(
                vols,
                forebay.Tensor("meta"),
                forebay.Bytes("note"),
                forebay.Fields("label_max"),
                decompress=decompress,
            ),
            device,
        )
    )
    # 10 volumes x 2 boxes / 4.
    assert [s for s, _ in joined] == [s for s, _ in alone] and len(joined) == 5
    for (_, j), (_, a) in zip(joined, alone):
        for k in (
            "row",
            "position",
            "epoch",
            "start",
            "center",
            "class",
            "image",
            "label",
            "label_max",
        ):
            np.testing.assert_array_equal(j[k], a[k], err_msg=k)
        _check_rows(j)
        assert j["failures"] == 0


@pytest.mark.parametrize(("device", "decompress"), CASES)
def test_a_failed_box_is_replaced_in_every_joined_source(
    vols: str, device: str, decompress: forebay.On
) -> None:
    """A box whose chunks fail takes another box of its step in every source: the patches as the
    engine alone replaces them, and the tensor, bytes and fields of the substitute's row, counted
    once."""
    forebay._forebay.inject_failures(decode_rows=list(BAD))
    try:
        alone = _steps(
            _out(_patches(vols, forebay.Fields("label_max"), decompress=decompress), device)
        )
        joined = _steps(
            _out(
                _patches(
                    vols,
                    forebay.Tensor("meta"),
                    forebay.Bytes("note"),
                    forebay.Fields("label_max"),
                    decompress=decompress,
                ),
                device,
            )
        )
    finally:
        forebay._forebay.inject_failures(decode_rows=[])
    assert sum(b["failures"] for _, b in joined) == sum(b["failures"] for _, b in alone) == 4
    for (_, j), (_, a) in zip(joined, alone):
        assert j["failures"] == a["failures"]
        for k in ("row", "position", "image", "label", "start"):
            np.testing.assert_array_equal(j[k], a[k], err_msg=k)
        assert not set(j["row"].tolist()) & set(BAD)
        _check_rows(j)


@gpu
def test_a_box_join_on_the_gpu_delivers_the_host_joins_batches(vols: str) -> None:
    """Joined on the GPU (patches decompressed by nvCOMP, failures replaced on the device), every
    output equals the host join's."""
    forebay._forebay.inject_failures(decode_rows=list(BAD))
    try:

        def pipe(device: str, decompress: forebay.On) -> list[tuple[int, dict[str, Any]]]:
            return _steps(
                _out(
                    _patches(
                        vols,
                        forebay.Tensor("meta"),
                        forebay.Fields("label_max"),
                        decompress=decompress,
                    ),
                    device,
                )
            )

        host = pipe("cpu", forebay.On.CPU)
        for dev in (pipe("cuda", forebay.On.CPU), pipe("cuda", forebay.On.GPU)):
            assert len(dev) == len(host)
            for (hs, h), (cs, c) in zip(host, dev):
                assert hs == cs and h.keys() == c.keys()
                for k in h:
                    np.testing.assert_array_equal(
                        np.asarray(h[k]), np.asarray(c[k]), err_msg=f"step {hs} {k}"
                    )
    finally:
        forebay._forebay.inject_failures(decode_rows=[])


def test_a_partial_epoch_end_joins_on_its_real_boxes(vols: str) -> None:
    """At a Last.PARTIAL epoch's end the joined box step holds only its real boxes, in every
    source."""
    p = _patches(
        vols,
        forebay.Tensor("meta"),
        forebay.Fields("label_max"),
        batch=3,
        last=forebay.Last.PARTIAL,
        shuffle=forebay.Shuffle.NONE,
    )
    got = _steps(_out(p, "cpu"))
    assert [len(b["row"]) for _, b in got] == [3] * 6 + [2]
    for _, b in got:
        assert len(b["image"]) == len(b["meta"]) == len(b["label_max"]) == len(b["row"])
        np.testing.assert_array_equal(b["image"][:, 0, 0, 0, 0], b["row"])
        np.testing.assert_array_equal(b["meta"][:, 0], b["row"])


def test_a_window_plan_joins_boxes_with_their_rows(vols: str) -> None:
    """On a window plan (each volume read whole once for its boxes) the joined sources share the
    plan's one window plan and deliver the boxes the engine delivers alone."""
    window = forebay.StorageWindow(reuse=2, pool_mb=1, block_mb=1)
    alone = _steps(_out(_patches(vols, shuffle=window), "cpu"))
    joined = _steps(
        _out(
            _patches(vols, forebay.Tensor("meta"), forebay.Fields("label_max"), shuffle=window),
            "cpu",
        )
    )
    assert len(joined) == len(alone)
    for (_, j), (_, a) in zip(joined, alone):
        for k in ("row", "position", "image", "start"):
            np.testing.assert_array_equal(j[k], a[k], err_msg=k)
        np.testing.assert_array_equal(j["meta"][:, 0], j["row"])


@pytest.fixture(scope="module")
def grid(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, np.ndarray]:
    """An 8 x 12 x 10 float32 array (chunks of 4 x 5 x 4) indexed in place."""
    z = pytest.importorskip("zarr")

    d = tmp_path_factory.mktemp("box-grid")
    values = np.arange(8 * 12 * 10, dtype=np.float32).reshape(8, 12, 10)
    root = z.open_group(str(d / "store.zarr"), mode="w", zarr_format=3)
    a = root.create_array(
        "v",
        shape=values.shape,
        chunks=(4, 5, 4),
        dtype="float32",
        fill_value=0,
        dimension_names=("t", "y", "x"),
    )
    a[:] = values
    forebay.index.zarr(str(d / "plain"), str(d / "store.zarr"), "v")
    return str(d / "plain"), values


def _windows(ds: str, *sources: Any, batch: int = 4, **plan: Any) -> forebay.Pipeline:
    """The grid's windows, and `sources` beside them."""
    p = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=batch,
        seed=2,
        units=forebay.Patches((4, 6, 5), at=forebay.Grid(stride=(2, 3, 5))),
        **plan,
    )
    return forebay.Pipeline(p, forebay.Tensor("v"), *sources)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_windows_come_with_their_origins(grid: tuple[str, np.ndarray], device: str) -> None:
    """A grid's windows with their origins as fields: each window cut from the array at its origin,
    every window of the grid once."""
    ds, values = grid
    pipe = _windows(
        ds, forebay.Fields("origin_t", "origin_y", "origin_x"), last=forebay.Last.PARTIAL
    )
    seen = set()
    for _, j in _steps(_out(pipe, device)):
        for w, t, y, x in zip(j["v"], j["origin_t"], j["origin_y"], j["origin_x"]):
            np.testing.assert_array_equal(w, values[t : t + 4, y : y + 6, x : x + 5])
            seen.add((int(t), int(y), int(x)))
    assert seen == {(t, y, x) for t in (0, 2, 4) for y in (0, 3, 6) for x in (0, 5)}


def test_resources_of_a_grid_say_what_they_leave_out(grid: tuple[str, np.ndarray]) -> None:
    report = _windows(grid[0]).resources()
    assert any("Zarr array's windows are not counted" in n for n in report.notes)


@gpu
def test_patch_cache_follows_decompression(vols: str) -> None:
    pipe = _patches(vols, decompress=forebay.On.GPU).to_torch("cuda:0")
    assert pipe._patch_args()[1]["decoded_pool_mb"] == 256
    assert pipe.tuned(forebay.Tuning())._patch_args()[1]["decoded_pool_mb"] == 256
    for mb in (0, 64):
        tuning = forebay.Tuning(pools=forebay.tuning.Pools(gpu_pool_mb=mb))
        assert pipe.tuned(tuning)._patch_args()[1].get("decoded_pool_mb", 0) == mb
    cpu = _patches(vols).to_torch("cuda:0")
    assert not cpu._patch_args()[1].get("decoded_pool_mb")


@gpu
def test_chunks_kept_on_the_gpu_do_not_change_the_batches(vols: str) -> None:
    off = forebay.Tuning(pools=forebay.tuning.Pools(gpu_pool_mb=0))
    plain = _steps(_patches(vols, decompress=forebay.On.GPU).to_torch("cuda:0", tuning=off))
    tuning = forebay.Tuning(pools=forebay.tuning.Pools(gpu_pool_mb=1))
    p = _patches(vols, decompress=forebay.On.GPU).to_torch("cuda:0", tuning=tuning)
    pooled = _steps(p)
    assert len(plain) == len(pooled) > 0
    for (s, a), (t, b) in zip(plain, pooled, strict=True):
        assert s == t and a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{k} of step {s}")


@gpu
def test_later_epochs_are_cut_from_the_gpu_pool(vols: str) -> None:
    tuning = forebay.Tuning(pools=forebay.tuning.Pools(gpu_pool_mb=64))
    p = _patches(vols).to_torch("cuda:0", tuning=tuning)
    with pytest.raises(ValueError, match="gpu_pool_mb"):
        next(p.steps())
    p = _patches(vols, decompress=forebay.On.GPU).to_torch("cuda:0", tuning=tuning)
    it = p.steps()
    for _ in range(30):
        next(it)
    counters = p._state["stats"]["lanes"][0].counters()
    it.close()
    # Every chunk is read once, and there are 27 a volume.
    assert 0 < counters["chunk_reads"] <= 27 * VOLUMES < counters["pool_hits"]
