"""Dataset.sql: the labels table of an indexed dataset (from its manifest) and of a primed one (Parquet)."""

import io
import os

import numpy as np
from PIL import Image

import forebay


def _dataset(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(32):
        p = tmp_path / f"{i}.jpg"
        b = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (24, 32, 3), np.uint8)).save(b, "JPEG", quality=80)
        p.write_bytes(b.getvalue())
        paths.append(str(p))
    out = str(tmp_path / "ds")
    os.makedirs(out)
    forebay.index.table(
        out,
        {"image": paths, "label": ["cat", "dog", "dog", "eel"] * 8, "score": np.linspace(0, 1, 32)},
        file_columns={"image": forebay.index.File()},
    )
    return forebay.Dataset(out)


def test_dataset_sql_over_labels(tmp_path):
    ds = _dataset(tmp_path)
    got = ds.sql("SELECT label, COUNT(*) AS n FROM labels GROUP BY label ORDER BY label")
    assert got == [{"label": "cat", "n": 8}, {"label": "dog", "n": 16}, {"label": "eel", "n": 8}]
    (row,) = ds.sql(
        "SELECT _row FROM labels WHERE label = ? AND score > ? ORDER BY _row LIMIT 1", "eel", 0.5
    )
    assert row["_row"] == 19


def test_primed_dataset_sql_reads_its_parquet_labels(tmp_path):
    ds = _dataset(tmp_path)
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0), forebay.Image()
    ).transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    out = str(tmp_path / "primed")
    forebay.priming.prime_for(
        pipe, out, codec=forebay.Codec.JPEG, verify=0
    )  # (noise: under the 30 dB floor)
    assert [f for f in os.listdir(f"{out}/labels") if f.endswith("-part-00000.parquet")]
    primed = forebay.Dataset(out)
    got = primed.sql("SELECT label, COUNT(*) AS n FROM labels GROUP BY label ORDER BY label")
    assert got == [{"label": "cat", "n": 8}, {"label": "dog", "n": 16}, {"label": "eel", "n": 8}]
    # The Parquet table is the primed rows' labels, row for row.
    names = primed.sql("SELECT _row, label FROM labels ORDER BY _row")
    a = forebay.annotations.attributes(primed)
    assert [r["label"] for r in names] == [a.names["label"][c] for c in a["label"]]


def test_prime_for_dry_run_writes_nothing(tmp_path):
    # A dry run estimates the primed size and returns without opening the primed dataset (none was written).
    ds = _dataset(tmp_path)
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0), forebay.Image()
    ).transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    out = str(tmp_path / "primed")
    rep = forebay.priming.prime_for(pipe, out, codec=forebay.Codec.JPEG, dry_run=True)
    assert rep.pipeline is None
    assert rep.estimated_stored_bytes > 0
    assert not os.path.exists(f"{out}/_forebay") and not os.path.exists(f"{out}/data")


def test_negative_parameters_are_not_comments():
    from forebay.sql import bind

    assert bind("x > 10-? AND y < ?", [-3, -0.5]) == "x > 10-(-3) AND y < (-0.5)"
