"""prime_for primes only the blob columns its pipeline reads, so a skipped column does not sit
between rows."""

import io

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer


def test_prime_for_skips_unread_columns(tmp_path):
    rng = np.random.default_rng(0)
    jpgs, aux = [], []
    for _ in range(64):
        b = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (40, 48, 3), np.uint8)).save(b, "JPEG", quality=80)
        jpgs.append(b.getvalue())
        aux.append(rng.bytes(5000))
    src = str(tmp_path / "src")
    with writer.Writer(
        src,
        {"image": writer.Blob(), "aux": writer.Blob(), "label": np.int64},
        kinds={"image": forebay.kinds.Kind(forebay.Codec.JPEG)},
    ) as w:
        w.write({"image": jpgs, "aux": aux, "label": [i % 4 for i in range(64)]})

    pipe = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(src), global_batch_size=16, seed=0), forebay.Image()
    ).transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    out = str(tmp_path / "prime")
    # Noise: under the 30 dB floor.
    rep = forebay.priming.prime_for(pipe, out, codec=forebay.Codec.JPEG, verify=0)
    assert rep.columns == ["image"]
    from forebay import _manifest as M

    # A primed manifest is grouped: locations from its index.
    m = M.read_rows(forebay.Dataset(out).manifest_path())
    assert not [c for c in m if c.startswith("aux.")]
    off, ln = (np.asarray(m[f"image_{k}"], np.int64) for k in ("offset", "len"))
    order = np.argsort(off)
    gaps = off[order][1:] - (off[order][:-1] + ln[order][:-1])
    # Only Arrow's framing between rows: a global shuffle primes one row per record batch (a few
    # hundred bytes of metadata; the 5,000-byte aux column would show).
    assert gaps.max() < 1024
    step, b = next(rep.pipeline.to_numpy().steps())
    assert b["image"].shape == (16, 3, 32, 32)


def test_order_by_a_column_is_a_spec_and_a_string_says_so(tmp_path):
    """Rows of one value are stored together, in the dataset's order within it."""
    schema = {"x": forebay.writer.Tensor(np.float32, (2,)), "scene": str}
    batch = {"x": np.ones((6, 2), np.float32), "scene": ["b", "a", "b", "a", "c", "b"]}
    ds = forebay.writer.write(tmp_path / "ds", schema, [batch]).dataset
    out = tmp_path / "out"
    forebay.prime(ds, out, order=forebay.priming.ByColumn("scene"))
    assert forebay.source_rows(forebay.Dataset(out)).tolist() == [1, 3, 0, 2, 5, 4]
    with pytest.raises(TypeError, match=r"pass forebay\.priming\.ByColumn\('scene'\), a pipeline"):
        forebay.prime(ds, out, order="scene")
    with pytest.raises(ValueError, match="no column 'secne'"):
        forebay.prime(ds, out, order=forebay.priming.ByColumn("secne"))


@pytest.mark.parametrize(
    ("dtype", "values", "want"),
    [
        (np.int64, [10, 2, -1, 2, 100], [2, 1, 3, 0, 4]),
        (np.float32, [10.0, np.nan, 2.5, np.nan, -3.0], [4, 2, 0, 1, 3]),
        (bool, [True, False, True, False, False], [1, 3, 4, 0, 2]),
        (str, ["10", "2", "b", "", "B"], [3, 0, 1, 4, 2]),
        (writer.List(np.int64), [[10], [2, 1], [2], [], [2, 0]], [3, 2, 4, 1, 0]),
    ],
)
def test_order_by_a_column_compares_values_of_its_type(tmp_path, dtype, values, want):
    schema = {"x": writer.Tensor(np.float32, (2,)), "key": dtype}
    ds = writer.write(
        tmp_path / "ds", schema, [{"x": np.ones((5, 2), np.float32), "key": values}]
    ).dataset
    forebay.prime(ds, tmp_path / "out", order=forebay.priming.ByColumn("key"))
    assert forebay.source_rows(forebay.Dataset(tmp_path / "out")).tolist() == want


def test_order_by_a_column_puts_null_rows_last():
    from forebay import priming

    numbers = np.ma.MaskedArray(np.array([3, 0, 10, 0, 2]), mask=[0, 1, 0, 1, 0])
    for col, want in ((numbers, [4, 0, 2, 1, 3]), (["b", None, "a", None, "c"], [2, 0, 4, 1, 3])):
        got = priming._order({"key": col}, priming.ByColumn("key"), 5)  # type: ignore[arg-type]
        assert got.tolist() == want


def test_prime_says_when_there_is_nothing_to_prime(tmp_path):
    n = 4
    values = writer.write(tmp_path / "v", {"label": np.int64}, [{"label": np.arange(n)}]).dataset
    with pytest.raises(ValueError, match="nothing to prime"):
        forebay.prime(values, tmp_path / "out")
    schema = {"x": writer.Tensor(np.float32, (2,)), "label": np.int64}
    ds = writer.write(
        tmp_path / "ds", schema, [{"x": np.ones((n, 2), np.float32), "label": np.arange(n)}]
    ).dataset
    with pytest.raises(ValueError, match=r"\['label'\] are not columns of media"):
        forebay.prime(ds, tmp_path / "out", columns=["label"])
    assert not (tmp_path / "out").exists()


def test_prime_preserves_float32_list_column_dtype(tmp_path):
    """Reordering rows during prime must not widen inner float32 list arrays to float64."""
    schema = {
        "x": writer.Tensor(np.float32, (2,)),
        "state": writer.List(np.float32),
    }
    rows = {
        "x": np.arange(8, dtype=np.float32).reshape(4, 2),
        "state": [np.array([i, i + 0.5], dtype=np.float32) for i in range(4)],
    }
    ds = writer.write(tmp_path / "ds", schema, [rows]).dataset
    out = tmp_path / "out"
    forebay.prime(ds, out, order=forebay.priming.ByColumn("state"))
    pipe = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(out), global_batch_size=4, shuffle=forebay.Shuffle.NONE),
        forebay.Fields("state"),
    )
    _, b = next(iter(pipe.to_numpy().epoch(0)))
    assert b["state"].dtype == np.float32
