"""Sources on the same rows join through one coordinator, whatever their engine: images, tensors,
decoders and raw byte columns. Each joined output is checked against its source decoded alone, slot
by slot, and a join on the GPU (the decoder's outputs uploaded by its decode thread, failures
replaced on the device) delivers what the host join delivers.

Row r holds an image of grey level r, a point cloud of r % 4 points (point k at (r, k, -r)), a
tensor of value r and a label r. The clouds of BAD_CLOUD rows are corrupt; the images of BAD_IMAGE
rows fail to read (injected)."""

from __future__ import annotations

import itertools
import os
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import length_of, offsets_of

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

ROWS = 24
BAD_CLOUD, BAD_IMAGE = (5, 13), (2, 13, 21)


def ply(r: int) -> bytes:
    """Row r's cloud as a binary little-endian PLY file."""
    points = np.array([[r, k, -r] for k in range(r % 4)], "<f4").reshape(-1, 3)
    head = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\n"
        "property float y\nproperty float z\nend_header\n"
    )
    return head.encode() + points.tobytes()


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("join-engines") / "ds"
    writer.write(
        str(d),
        {
            "image": writer.Image(),
            "cloud": writer.Blob(),
            "note": writer.Blob(),
            "raw": writer.Tensor(forebay.DType.INT32, (1,)),
            "label": np.int64,
        },
        [
            {
                "image": [np.full((12, 12, 3), r, np.uint8) for r in range(ROWS)],
                "cloud": [b"not a ply file" if r in BAD_CLOUD else ply(r) for r in range(ROWS)],
                "note": [f"row {r}".encode() * (r % 3 + 1) for r in range(ROWS)],
                "raw": [np.array([r], np.int32) for r in range(ROWS)],
                "label": list(range(ROWS)),
            }
        ],
    )
    return str(d)


def _plan(ds: str, batch: int = 6, **kw: Any) -> forebay.Plan:
    return forebay.Plan(forebay.Dataset(ds), global_batch_size=batch, seed=7, **kw)


def _out(
    p: forebay.Pipeline, device: str, failed_step: forebay.FailedStep | None = None
) -> forebay.Pipeline:
    return (
        p.to_numpy(failed_step=failed_step)
        if device == "cpu"
        else p.to_torch("cuda:0", failed_step=failed_step)
    )


def _host(v: Any) -> np.ndarray:
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v)


def _clouds(b: dict[str, Any]) -> list[np.ndarray]:
    pts, offs = _host(b["cloud"]).reshape(-1, 3), _host(b[offsets_of("cloud")])
    return [pts[offs[i] : offs[i + 1]] for i in range(len(offs) - 1)]


def _check(b: dict[str, Any]) -> None:
    """Every joined output of slot i is row i's, as each source decodes it alone."""
    rows = _host(b["row"])
    if "image" in b:
        np.testing.assert_array_equal(_host(b["image"])[:, 0, 0, 0], rows)
    if offsets_of("cloud") in b:  # (the decoded clouds; Bytes("cloud") delivers the stored bytes)
        for r, pts in zip(rows.tolist(), _clouds(b)):
            np.testing.assert_array_equal(
                pts, np.array([[r, k, -r] for k in range(r % 4)], np.float32).reshape(-1, 3)
            )
        np.testing.assert_array_equal(_host(b[length_of("cloud")]), rows % 4)
    if "raw" in b:
        np.testing.assert_array_equal(_host(b["raw"]).reshape(-1), rows)
    if "note" in b:
        assert b["note"] == [f"row {r}".encode() * (r % 3 + 1) for r in rows.tolist()]


def _epochs(
    p: forebay.Pipeline, epochs: int = 2, bad_image: bool = False
) -> list[tuple[int, dict[str, Any], int]]:
    if bad_image:
        forebay._forebay.inject_failures(io_rows=list(BAD_IMAGE))
    try:
        out = []
        for e in range(epochs):
            for s, b in p.epoch(e):
                _check(b)
                out.append(
                    (
                        s,
                        {
                            k: (list(v) if isinstance(v, list) else _host(v).copy())
                            for k, v in b.items()
                            if k
                            in (
                                "row",
                                "position",
                                "image",
                                "cloud",
                                offsets_of("cloud"),
                                "raw",
                                "note",
                            )
                        },
                        int(b["failures"]),
                    )
                )
        return out
    finally:
        forebay._forebay.inject_failures()


CLOUD = forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud"))
RAW = forebay.Tensor("raw")


@pytest.mark.parametrize("device", DEVICES)
def test_images_and_a_decoder_join_with_every_failure_replaced_whole(
    rows: str, device: str
) -> None:
    """An image read failure and a corrupt cloud are each replaced, whole, in both engines, and
    counted once."""
    pipe = _out(
        forebay.Pipeline(_plan(rows), forebay.Image(), CLOUD).transform(forebay.Resize((12, 12))),
        device,
    )
    got = _epochs(pipe, bad_image=True)
    delivered = [r for _, b, _ in got for r in b["row"].tolist()]
    assert not set(delivered) & set(BAD_CLOUD + BAD_IMAGE)
    bad = set(BAD_CLOUD + BAD_IMAGE)
    assert sum(f for *_, f in got) == sum(len(pipe.positions_of(r, epochs=range(2))) for r in bad)


def test_a_join_without_failures_delivers_each_source_alone(rows: str) -> None:
    """With nothing failing, the joined rows are the rows each source plans alone, and every output
    is that source's own."""
    clean = forebay.Order([r for r in range(ROWS) if r not in BAD_CLOUD])
    joined = forebay.Pipeline(_plan(rows, order=clean), forebay.Image(), CLOUD, RAW).transform(
        forebay.Resize((12, 12))
    )
    alone = [
        forebay.Pipeline(_plan(rows, order=clean), forebay.Image()).transform(
            forebay.Resize((12, 12))
        ),
        forebay.Pipeline(_plan(rows, order=clean), CLOUD),
        forebay.Pipeline(_plan(rows, order=clean), RAW),
    ]
    got = _epochs(joined.to_numpy(), epochs=1)
    for p in alone:
        want = _epochs(p.to_numpy(), epochs=1)
        assert [b["row"].tolist() for _, b, _ in want] == [b["row"].tolist() for _, b, _ in got]
        for (_, w, _), (_, g, _) in zip(want, got):
            for k in set(w) & {"image", "cloud", "raw"}:
                np.testing.assert_array_equal(w[k], g[k])


def test_raw_byte_columns_join_each_other_and_a_tensor(rows: str) -> None:
    """Several raw byte columns are decode lanes of their own, joined with each other and with a
    tensor."""
    pipe = forebay.Pipeline(_plan(rows), RAW, forebay.Bytes("note", "cloud")).to_numpy()
    for _, b in pipe.epoch(0):
        _check(b)
        assert b["cloud"] == [
            b"not a ply file" if r in BAD_CLOUD else ply(r) for r in b["row"].tolist()
        ]


@pytest.mark.parametrize("device", DEVICES)
def test_a_lost_step_is_delivered_zeroed_in_every_engine(rows: str, device: str) -> None:
    """A step every example of which failed in some engine is delivered zeroed under
    FailedStep.DELIVER: the image zeroed, every cloud empty, each slot with its planned row and
    `valid` False."""
    order = forebay.Order([5, 13, 0, 1])  # (step 0: both clouds corrupt)
    pipe = _out(
        forebay.Pipeline(_plan(rows, batch=2, order=order), forebay.Image(), CLOUD).transform(
            forebay.Resize((12, 12))
        ),
        device,
        failed_step=forebay.FailedStep.DELIVER,
    )
    (_, b), (_, after) = itertools.islice(pipe.epoch(0), 2)
    assert _host(b["row"]).tolist() == [5, 13] and int(b["failures"]) == 2
    assert not _host(b["image"]).any()
    assert _host(b[length_of("cloud")]).tolist() == [0, 0] and _host(b["cloud"]).size == 0
    assert b["valid"].tolist() == [False, False] and after["valid"].tolist() == [True, True]


@gpu
def test_a_join_on_the_gpu_delivers_the_host_joins_batches(rows: str) -> None:
    """The decoder's outputs, uploaded by its decode thread and resolved on the device, equal the
    host join's."""

    def pipe(device: str) -> forebay.Pipeline:
        return _out(
            forebay.Pipeline(_plan(rows), forebay.Image(), CLOUD, RAW).transform(
                forebay.Resize((12, 12))
            ),
            device,
        )

    host, cuda = _epochs(pipe("cpu"), bad_image=True), _epochs(pipe("cuda"), bad_image=True)
    assert len(host) == len(cuda)
    for (hs, h, hf), (cs, c, cf) in zip(host, cuda):
        assert (hs, hf) == (cs, cf)
        for k in h:
            np.testing.assert_array_equal(
                np.asarray(h[k]), np.asarray(c[k]), err_msg=f"step {hs} {k}"
            )
    b = next(iter(pipe("cuda").epoch(0)))[1]
    assert b["cloud"].is_cuda and b[offsets_of("cloud")].is_cuda


def test_fields_come_with_patches_by_row(tmp_path: Any) -> None:
    """Fields beside patches are each box's row's, gathered by the delivered rows."""
    from forebay.tools import ingest_volumes

    cases = [
        (
            np.full((8, 8, 8), r, np.float32),
            ((np.arange(512) % 2) * (r % 3 + 1)).reshape(8, 8, 8).astype(np.uint8),
        )
        for r in range(4)
    ]
    ds = ingest_volumes.ingest(str(tmp_path / "vols"), cases, chunk=4, verbose=False)
    units = forebay.Boxes(
        size=(4, 4, 4), per_row=2, centre=forebay.Foreground("label", fraction=0.5)
    )
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=4, seed=0, units=units)
    pipe = forebay.Pipeline(
        plan,
        forebay.Tensor("image", role=forebay.Role.IMAGE),
        forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
        forebay.Fields("label_max"),
    ).to_numpy()
    seen = 0
    for _, b in pipe.epoch(0):
        rows = np.asarray(b["row"])
        np.testing.assert_array_equal(np.asarray(b["label_max"]), rows % 3 + 1)
        np.testing.assert_array_equal(
            np.asarray(b["image"])[:, 0, 0, 0, 0], rows
        )  # (box of case r: all r)
        seen += len(rows)
    assert seen == 8


@pytest.mark.parametrize("device", DEVICES)
def test_a_partial_epoch_end_joins_on_its_real_examples(rows: str, device: str) -> None:
    """At a Last.PARTIAL epoch's end every engine keeps the step's padding slots for the join, and
    the delivered batch holds only the real examples: rows, images, and the decoder's offsets
    alike."""
    clean = forebay.Order([r for r in range(ROWS) if r not in BAD_CLOUD])
    plan = _plan(rows, batch=5, order=clean, last=forebay.Last.PARTIAL)
    pipe = _out(
        forebay.Pipeline(plan, forebay.Image(), CLOUD).transform(forebay.Resize((12, 12))), device
    )
    got = _epochs(pipe, epochs=1)
    sizes = [len(b["row"]) for _, b, _ in got]
    assert sizes == [5, 5, 5, 5, 2]
    assert [len(b[offsets_of("cloud")]) for _, b, _ in got] == [n + 1 for n in sizes]
