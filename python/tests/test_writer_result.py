"""The writer returns what the indexers return: the dataset, ready for a plan."""

from pathlib import Path

import numpy as np

import forebay
from forebay import writer


def test_write_and_finish_return_the_dataset(tmp_path: Path) -> None:
    schema = {"x": writer.Tensor(np.float32, (2,)), "y": np.int64}
    batch = {"x": np.ones((4, 2), np.float32), "y": np.arange(4)}
    first = writer.write(tmp_path / "a", schema, [batch, batch])
    w = writer.Writer(tmp_path / "b", schema)
    w.write(batch)
    second = w.finish()
    for out, name, rows in ((first, "a", 8), (second, "b", 4)):
        assert isinstance(out, forebay.index.Indexed)
        assert out.dataset == forebay.Dataset(tmp_path / name)
        assert out.rows == rows and set(out.columns) >= {"x", "y"}
        assert Path(out.manifest_path).is_file()
    plan = forebay.Plan(second.dataset, global_batch_size=4, shuffle=forebay.Shuffle.NONE)
    _, got = next(forebay.Pipeline(plan, forebay.Fields("y")).to_numpy().epoch(0))
    assert got["y"].tolist() == [0, 1, 2, 3]
