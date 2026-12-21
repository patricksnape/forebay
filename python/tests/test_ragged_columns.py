"""Any number of columns of rows of different lengths, read unpadded, in one pipeline.

Each such column (a `Kind` whose first axis is None, read without `pad=` or `shape=`) arrives as its
rows end to end beside `forebay.keys.offsets_of(column)` and `length_of(column)`, decoded by a
decode engine of its own; the engines join natively with each other and with the pipeline's other
engines (images, padded tensors). A graph is the example: node features `[n_atoms, F]` and edges
`[n_bonds, 2]`, a different number of each per row.

Row r's arrays encode r (`_nodes`, `_edges`, `_feats`), so every delivered slot is checked against
its `row`, and a corrupt row in one column replaces the whole example in every column."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import is_null_of, length_of, offsets_of
from forebay.options import DType

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]

ROWS = 24
#: Rows whose nodes, and rows whose edges, are not whole rows (`corrupt`).
BAD_NODES, BAD_EDGES = (5,), (11, 17)


def _nodes(r: int) -> np.ndarray:
    """Row r's node features: 1 + r % 3 nodes of 4 features, node k's features 100 * r + 4 * k +
    j."""
    n = 1 + r % 3
    return (100 * r + np.arange(n * 4, dtype=np.float32)).reshape(n, 4)


def _edges(r: int) -> np.ndarray:
    """Row r's edges: r % 4 of them (row 0, 4, ... has none), edge k is (r, k)."""
    return np.array([[r, k] for k in range(r % 4)], np.int64).reshape(-1, 2)


def _feats(r: int) -> np.ndarray:
    """Row r's third ragged column: 2 + r % 2 rows of 3, all r."""
    return np.full((2 + r % 2, 3), r, np.int16)


WANT = {"nodes": _nodes, "edges": _edges, "feats": _feats}


@pytest.fixture(scope="module")
def graphs(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Row r: three ragged columns, a padded-to-be `boxes` (1 + r % 4 boxes of r), an image of grey
    10 * r and label r."""
    d = tmp_path_factory.mktemp("graphs") / "ds"
    schema = {
        "nodes": writer.Tensor(DType.FLOAT32, (None, 4)),
        "edges": writer.Tensor(DType.INT64, (None, 2)),
        "feats": writer.Tensor(DType.INT16, (None, 3)),
        "boxes": writer.Tensor(DType.FLOAT32, (None, 4)),
        "image": writer.Image(),
        "label": np.int64,
    }
    writer.write(
        str(d),
        schema,
        [
            {
                "nodes": [_nodes(r) for r in range(ROWS)],
                "edges": [_edges(r) for r in range(ROWS)],
                "feats": [_feats(r) for r in range(ROWS)],
                "boxes": [np.full((1 + r % 4, 4), r, np.float32) for r in range(ROWS)],
                "image": [np.full((12, 12, 3), 10 * r, np.uint8) for r in range(ROWS)],
                "label": list(range(ROWS)),
            }
        ],
    )
    return str(d)


@pytest.fixture(scope="module")
def corrupt(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The nodes and edges of `graphs` as stored rows, with BAD_NODES' nodes and BAD_EDGES' edges
    cut short."""
    d = tmp_path_factory.mktemp("corrupt") / "ds"
    nodes = [
        _nodes(r).tobytes()[:-4] if r in BAD_NODES else _nodes(r).tobytes() for r in range(ROWS)
    ]
    edges = [
        _edges(r).tobytes()[:-4] if r in BAD_EDGES else _edges(r).tobytes() for r in range(ROWS)
    ]
    kinds = {
        "nodes": forebay.kinds.Kind(forebay.Codec.RAW, dtype=DType.FLOAT32, shape=(None, 4)),
        "edges": forebay.kinds.Kind(forebay.Codec.RAW, dtype=DType.INT64, shape=(None, 2)),
    }
    writer.write(
        str(d),
        {"nodes": writer.Blob(), "edges": writer.Blob(), "label": np.int64},
        [{"nodes": nodes, "edges": edges, "label": list(range(ROWS))}],
        kinds=kinds,
    )
    return str(d)


def _plan(ds: str, batch: int = 6, **kw: Any) -> forebay.Plan:
    return forebay.Plan(forebay.Dataset(ds), global_batch_size=batch, seed=3, **kw)


def _out(p: forebay.Pipeline, device: str) -> forebay.Pipeline:
    return p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")


def _host(b: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()}


def _check(b: dict[str, Any], columns: tuple[str, ...], key: dict[str, str] | None = None) -> None:
    """Assert every slot of each ragged column holds its row's array, with offsets from 0 and
    lengths."""
    rows = np.asarray(b["row"])
    np.testing.assert_array_equal(np.asarray(b["label"]), rows)
    for c in columns:
        k = (key or {}).get(c, c)
        vals, off, n = np.asarray(b[k]), np.asarray(b[offsets_of(k)]), np.asarray(b[length_of(k)])
        assert off[0] == 0 and len(off) == len(rows) + 1 and off[-1] == len(vals), (c, off)
        np.testing.assert_array_equal(n, np.diff(off))
        for i, r in enumerate(rows.tolist()):
            np.testing.assert_array_equal(
                vals[off[i] : off[i + 1]], WANT[c](r), err_msg=f"{c}: slot {i}, row {r}"
            )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("columns", [("nodes", "edges"), ("nodes", "edges", "feats")])
def test_several_ragged_columns_arrive_unpadded_in_one_pipeline(
    graphs: str, device: str, columns: tuple[str, ...]
) -> None:
    srcs = [forebay.Tensor(c) for c in columns]
    pipe = _out(forebay.Pipeline(_plan(graphs), *srcs, forebay.Fields("label")), device)
    seen: list[int] = []
    for _, b in pipe.epoch(0):
        if device != "cpu":
            assert all(b[k].is_cuda for c in columns for k in (c, offsets_of(c)))
        b = _host(b)
        _check(b, columns)
        seen += np.asarray(b["row"]).tolist()
    assert sorted(seen) == list(range(ROWS))


def test_each_ragged_column_takes_its_own_name(graphs: str) -> None:
    pipe = forebay.Pipeline(
        _plan(graphs),
        forebay.Tensor("nodes", name="atoms"),
        forebay.Tensor("edges", name="bonds"),
        forebay.Fields("label"),
    ).to_numpy()
    b = pipe.batch_at(0)
    assert {
        "atoms",
        offsets_of("atoms"),
        length_of("atoms"),
        "bonds",
        offsets_of("bonds"),
    } <= b.keys()
    assert not {"nodes", "edges", offsets_of("edges")} & b.keys()
    _check(b, ("nodes", "edges"), key={"nodes": "atoms", "edges": "bonds"})


@pytest.mark.parametrize("device", DEVICES)
def test_ragged_columns_join_a_padded_one_and_an_image(graphs: str, device: str) -> None:
    p = forebay.Pipeline(
        _plan(graphs),
        forebay.Image(),
        forebay.Tensor("nodes"),
        forebay.Tensor("edges"),
        forebay.Tensor("boxes", pad=4),
        forebay.Fields("label"),
    ).transform(forebay.Resize((8, 8)))
    n = 0
    for _, b in _out(p, device).epoch(0):
        b = _host(b)
        _check(b, ("nodes", "edges"))
        rows = np.asarray(b["row"])
        img, boxes, blen = (
            np.asarray(b["image"]),
            np.asarray(b["boxes"]),
            np.asarray(b[length_of("boxes")]),
        )
        assert boxes.shape == (len(rows), 4, 4)
        for i, r in enumerate(rows.tolist()):
            assert (img[i] == 10 * r).all(), (i, r)
            assert (
                blen[i] == 1 + r % 4
                and (boxes[i, : blen[i]] == r).all()
                and not boxes[i, blen[i] :].any()
            )
        n += len(rows)
    assert n == ROWS


def test_a_checkpoint_resumes_the_same_rows(graphs: str) -> None:
    def pipe() -> forebay.Pipeline:
        return forebay.Pipeline(
            _plan(graphs, last=forebay.Last.WRAP),
            forebay.Tensor("nodes"),
            forebay.Tensor("edges"),
            forebay.Tensor("feats"),
            forebay.Fields("label"),
        ).to_numpy()

    straight = [_host(b) for _, (_, b) in zip(range(6), pipe().steps())]
    first = pipe()
    it = first.steps()
    for _ in range(3):
        next(it)
    state = first.state_dict()
    it.close()  # type: ignore[attr-defined]
    again = pipe()
    again.load_state_dict(state)
    it = again.steps()
    for want in straight[3:]:
        step, b = next(it)
        np.testing.assert_array_equal(np.asarray(b["row"]), np.asarray(want["row"]))
        _check(_host(b), ("nodes", "edges", "feats"))
    it.close()  # type: ignore[attr-defined]


def test_the_view_shows_each_ragged_columns_engine(graphs: str) -> None:
    pipe = forebay.Pipeline(
        _plan(graphs), forebay.Tensor("nodes"), forebay.Tensor("edges")
    ).to_numpy()
    v = pipe.view(steps=3)
    rows = np.concatenate([np.asarray(b["row"]) for _, (_, b) in zip(range(3), pipe.steps())])
    np.testing.assert_array_equal(np.asarray(v.samples["row"]), rows)
    assert {"bytes_nodes", "bytes_edges"} <= v.samples.keys()
    np.testing.assert_array_equal(
        np.asarray(v.samples["bytes"]),
        np.asarray(v.samples["bytes_nodes"]) + np.asarray(v.samples["bytes_edges"]),
    )
    np.testing.assert_array_equal(
        np.asarray(v.samples["bytes_nodes"])[:6], [_nodes(int(r)).nbytes for r in rows[:6]]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_a_corrupt_row_in_one_ragged_column_replaces_the_example_in_every_column(
    corrupt: str, device: str
) -> None:
    pipe = _out(
        forebay.Pipeline(
            _plan(corrupt),
            forebay.Tensor("nodes"),
            forebay.Tensor("edges"),
            forebay.Fields("label"),
        ),
        device,
    )
    failures, seen = 0, set()
    with pytest.warns(RuntimeWarning, match="failed to read or decode"):
        for _, b in pipe.epoch(0):
            b = _host(b)
            rows = np.asarray(b["row"])
            assert not np.isin(rows, (*BAD_NODES, *BAD_EDGES)).any(), rows
            # Each slot's nodes, edges and label are its row's.
            _check(b, ("nodes", "edges"))
            # (a replaced slot repeats its substitute whole: the same position and draw key)
            pos, draw = np.asarray(b["position"]), np.asarray(b["draw"])
            for p in np.unique(pos):
                assert len(set(draw[pos == p].tolist())) == 1
            failures += int(b["failures"])
            seen |= set(rows.tolist())
    # Each failed example counted once.
    assert failures == len(BAD_NODES) + len(BAD_EDGES)
    assert seen == set(range(ROWS)) - {*BAD_NODES, *BAD_EDGES}


def test_an_empty_ragged_row_is_no_rows(graphs: str) -> None:
    b = (
        forebay.Pipeline(
            _plan(graphs, batch=ROWS, shuffle=forebay.Shuffle.NONE),
            forebay.Tensor("edges"),
            forebay.Tensor("nodes"),
        )
        .to_numpy()
        .batch_at(0)
    )
    rows = np.asarray(b["row"])
    np.testing.assert_array_equal(np.asarray(b[length_of("edges")]), rows % 4)
    if is_null_of("edges") in b:
        np.testing.assert_array_equal(np.asarray(b[is_null_of("edges")]), rows % 4 == 0)


def test_what_ragged_columns_cannot_join_says_what_to_do(tmp_path: Path, graphs: str) -> None:
    with pytest.raises(ValueError, match=r"a Python source joins no other engine.*pad=n"):
        forebay.Pipeline(_plan(graphs), forebay.Tensor("nodes"), forebay.Python(lambda s: s))
    # (a key a ragged column derives that is also a column of the dataset)
    d = tmp_path / "clash"
    writer.write(
        str(d),
        {
            "nodes": writer.Tensor(DType.FLOAT32, (None, 4)),
            "edges": writer.Tensor(DType.INT64, (None, 2)),
            "edges_offsets": np.int64,
        },
        [
            {
                "nodes": [_nodes(r) for r in range(4)],
                "edges": [_edges(r) for r in range(4)],
                "edges_offsets": [0] * 4,
            }
        ],
    )
    with pytest.raises(ValueError, match="edges_offsets"):
        forebay.Pipeline(_plan(str(d), batch=2), forebay.Tensor("nodes"), forebay.Tensor("edges"))
