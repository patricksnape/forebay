"""A chunked array says so in its kind, and a tensor of it on boxes or windows is cut by the box
engine.

`forebay.tools.ingest_volumes` records `Codec.VOLUME` for a volume's image and label, and
`forebay.index.zarr` records `Codec.ZARR` for the array it indexes. Under `forebay.Boxes`, or over a
Zarr array's windows, a `forebay.Tensor` of such a column is the box engine's box of it, checked
against the volume or array cut by hand; a tensor of any other kind is read whole per row by the
tensor engine, beside it. Without the marker (a volume written with the plain writer), the same
column is a per-row tensor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import _routing, writer
from forebay.kinds import Kind, kinds

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

VOLUMES = 6
SIZE = (6, 6, 6)


def _volume(r: int) -> tuple[np.ndarray, np.ndarray]:
    img = (np.arange(12**3).reshape(12, 12, 12) + 1000 * r).astype(np.int16)
    lab = ((np.arange(12**3) % 2) * (r % 3)).reshape(12, 12, 12).astype(np.uint8)
    return img, lab


@pytest.fixture(scope="module")
def vols(tmp_path_factory: pytest.TempPathFactory) -> str:
    from forebay.tools.ingest_volumes import ingest

    d = str(tmp_path_factory.mktemp("chunked") / "vols")
    return ingest(d, [_volume(r) for r in range(VOLUMES)], chunk=4, verbose=False)


def _box_of(vol: np.ndarray, image: np.ndarray) -> tuple[int, int, int]:
    """The origin of the box `image` inside `vol` (each voxel of `vol` is distinct)."""
    z, y, x = np.argwhere(vol == image[(0,) * image.ndim])[0]
    return int(z), int(y), int(x)


BOXES = forebay.Boxes(size=SIZE, per_row=2, center=forebay.Foreground("label"))
IMAGE = forebay.Tensor("image", role=forebay.Role.IMAGE)
LABEL = forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image")


def test_ingest_records_the_chunked_kind(vols: str) -> None:
    ks = kinds(forebay.Dataset(vols))
    assert ks["image"].codec is forebay.Codec.VOLUME and ks["label"].codec is forebay.Codec.VOLUME


def test_volume_tensor_on_boxes_is_the_box(vols: str) -> None:
    """`forebay.Tensor("label")` on boxes is each box's label: the label volume cut at the image
    box's origin."""
    ds = forebay.Dataset(vols)
    p = forebay.Pipeline(forebay.Plan(ds, global_batch_size=4, seed=2, units=BOXES), IMAGE, LABEL)
    route = _routing.route(p)
    assert [b.engine for b in route.branches] == [_routing.Engine.BOXES]
    assert [s.content for s in route.branches[0].sources] == [_routing.Content.VOLUME] * 2
    seen = 0
    for _, b in p.to_numpy().epoch(0):
        for i, r in enumerate(np.asarray(b["row"]).tolist()):
            img, lab = _volume(r)
            z, y, x = _box_of(img, np.asarray(b["image"][i, 0]))
            np.testing.assert_array_equal(
                np.asarray(b["label"][i, 0]), lab[z : z + 6, y : y + 6, x : x + 6]
            )
            seen += 1
    assert seen >= VOLUMES


def test_row_tensor_beside_boxes_joins(tmp_path: Path) -> None:
    """A per-row tensor beside the boxes is read whole by the tensor engine, joined with the box
    engine, while the chunked label stays the box engine's."""
    from forebay.tools.ingest_volumes import encode_case

    d = str(tmp_path / "v")
    blobs = [encode_case(*_volume(r), chunk=4, frame_kb=16) for r in range(VOLUMES)]
    chunked = Kind(forebay.Codec.VOLUME)
    writer.write(
        d,
        {
            "image": writer.Blob(),
            "label": writer.Blob(),
            "patch_index": writer.Blob(),
            "meta": writer.Tensor(forebay.DType.INT32, (2,)),
            "label_max": np.int32,
        },
        [
            {
                "image": [b[0] for b in blobs],
                "label": [b[1] for b in blobs],
                "patch_index": [b[2] for b in blobs],
                "meta": [np.array([r, -r], np.int32) for r in range(VOLUMES)],
                "label_max": [r % 3 for r in range(VOLUMES)],
            }
        ],
        group_rows=1,
        kinds={"image": chunked, "label": chunked},
    )
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(d), global_batch_size=4, seed=1, units=BOXES),
        IMAGE,
        LABEL,
        forebay.Tensor("meta"),
    )
    route = _routing.route(p)
    assert [b.engine for b in route.branches] == [_routing.Engine.BOXES, _routing.Engine.TENSOR]
    assert route.branches[1].sources[0].columns == ("meta",)
    for _, b in p.to_numpy().epoch(0):
        rows = np.asarray(b["row"])
        np.testing.assert_array_equal(np.asarray(b["meta"]), np.stack([rows, -rows], 1))
        for i, r in enumerate(rows.tolist()):
            img, lab = _volume(r)
            z, y, x = _box_of(img, np.asarray(b["image"][i, 0]))
            np.testing.assert_array_equal(
                np.asarray(b["label"][i, 0]), lab[z : z + 6, y : y + 6, x : x + 6]
            )


def test_unmarked_volume_column_is_a_row_tensor(tmp_path: Path) -> None:
    """Without the chunked kind, a tensor of the label column is a per-row tensor (the tensor
    engine's)."""
    from forebay.tools.ingest_volumes import encode_case

    d = str(tmp_path / "v")
    blobs = [encode_case(*_volume(r), chunk=4, frame_kb=16) for r in range(VOLUMES)]
    writer.write(
        d,
        {
            "image": writer.Blob(),
            "label": writer.Blob(),
            "patch_index": writer.Blob(),
            "other": writer.Blob(),
            "label_max": np.int32,
        },
        [
            {
                "image": [b[0] for b in blobs],
                "label": [b[1] for b in blobs],
                "patch_index": [b[2] for b in blobs],
                "other": [b[1] for b in blobs],
                "label_max": [r % 3 for r in range(VOLUMES)],
            }
        ],
        group_rows=1,
    )
    forebay.kinds.set_kinds(forebay.Dataset(d), {"image": Kind(forebay.Codec.VOLUME)})
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(d), global_batch_size=4, seed=1, units=BOXES),
        IMAGE,
        forebay.Tensor("other", dtype=forebay.DType.UINT8, shape=(4,)),
    )
    assert [s.content for b in _routing.route(p).branches for s in b.sources] == [
        _routing.Content.VOLUME,
        _routing.Content.TENSOR,
    ]


def test_zarr_array_on_its_grid(tmp_path: Path) -> None:
    """`forebay.index.zarr` records the array's kind; `forebay.Tensor(<array>)` over its windows is
    each window (the array cut at each window's origin), and another chunked column is refused."""
    zarr = pytest.importorskip("zarr")
    shape, chunks = (20, 17, 15), (8, 8, 8)
    v = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    path = str(tmp_path / "store.zarr")
    root = zarr.open_group(path, mode="w", zarr_format=3)
    a = root.create_array(
        "t2m",
        shape=shape,
        chunks=chunks,
        dtype="float32",
        fill_value=0,
        dimension_names=("time", "lat", "lon"),
    )
    a[:] = v
    ix = forebay.index.zarr(str(tmp_path / "w"), path, "t2m")
    grid = forebay.Grid("t2m", size=(4, 5, 6), stride=(4, 4, None))
    k = kinds(ix.dataset)["t2m"]
    assert (k.codec, k.dtype, k.shape) == (forebay.Codec.ZARR, forebay.DType.FLOAT32, shape)
    plan = forebay.Plan(
        ix.dataset, global_batch_size=8, seed=0, last=forebay.Last.PARTIAL, units=grid
    )
    p = forebay.Pipeline(
        plan, forebay.Tensor("t2m"), forebay.Fields("origin_time", "origin_lat", "origin_lon")
    )
    assert [b.engine for b in _routing.route(p).branches] == [_routing.Engine.BOXES]
    n = 0
    for _, b in p.to_numpy().epoch(0):
        for i in range(len(b["row"])):
            t, la, lo = int(b["origin_time"][i]), int(b["origin_lat"][i]), int(b["origin_lon"][i])
            np.testing.assert_array_equal(
                np.asarray(b["t2m"][i]), v[t : t + 4, la : la + 5, lo : lo + 6]
            )
            n += 1
    assert n == plan.samples(0) == 5 * 4 * 2
    forebay.kinds.set_kinds(ix.dataset, {"other": Kind(forebay.Codec.ZARR)})
    with pytest.raises(ValueError, match="reads windows of that array"):
        forebay.Pipeline(
            forebay.Plan(ix.dataset, global_batch_size=8, seed=0, units=grid),
            forebay.Fields("source"),
        )


def test_anywhere_centres_boxes_on_any_voxel(vols: str) -> None:
    """`forebay.Anywhere()` centres boxes on uniform voxels: each box's class is the label at its
    centre, and both classes of a two-class volume are centres."""
    plan = forebay.Plan(
        forebay.Dataset(vols),
        global_batch_size=4,
        seed=3,
        units=forebay.Boxes(size=SIZE, per_row=8, center=forebay.Anywhere()),
    )
    v = plan.view(steps=plan.steps(0)).samples
    classes = set()
    for r, c, z, y, x in zip(v["row"], v["class"], v["center_d"], v["center_h"], v["center_w"]):
        _, lab = _volume(int(r))
        assert int(c) == int(lab[z, y, x])
        classes.add(int(c))
    assert len(classes) >= 2
