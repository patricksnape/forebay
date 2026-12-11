"""forebay.index.from_loader: an existing loader's samples written under a schema, checked for randomness."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer


class Scans:
    """A map-style dataset: a ragged float volume, an RGB image, a 16-bit mask, bytes, a label and a name."""

    def __len__(self) -> int:
        return 10

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(i)  # (seeded by the index: deterministic)
        return {"volume": rng.random((1 + i % 3, 4)).astype(np.float32),
                "image": rng.integers(0, 256, (6, 5, 3), dtype=np.uint8),
                "mask": rng.integers(0, 4000, (6, 5), dtype=np.uint16),
                "raw": bytes([i] * (i + 1)), "label": i % 4, "name": f"scan{i}"}


SCHEMA = {"volume": writer.Tensor(forebay.DType.FLOAT32, (None, 4)), "image": writer.Image(),
          "mask": writer.Image(), "raw": writer.Blob(), "label": np.int64, "name": str}


def test_samples_round_trip_through_the_schema(tmp_path: Path) -> None:
    from PIL import Image

    ix = forebay.index.from_loader(str(tmp_path / "ds"), Scans(), SCHEMA)
    assert ix.rows == 10
    plan = forebay.Plan(ix.dataset, global_batch_size=10, seed=0, shuffle=forebay.Shuffle.NONE)

    def read(sample: dict) -> dict:
        vol = np.frombuffer(sample["volume"], np.float32).reshape(-1, 4)
        img = np.asarray(Image.open(io.BytesIO(bytes(sample["image"]))))
        mask = np.asarray(Image.open(io.BytesIO(bytes(sample["mask"]))))
        ok = (np.array_equal(vol, Scans()[sample["row"]]["volume"]) and np.array_equal(img, Scans()[sample["row"]]["image"])
              and np.array_equal(mask.astype(np.uint16), Scans()[sample["row"]]["mask"])
              and bytes(sample["raw"]) == Scans()[sample["row"]]["raw"])
        return {"ok": np.bool_(ok)}

    pipe = forebay.Pipeline(plan).python(read, columns=["volume", "image", "mask", "raw"]).fields(
        "label").to_numpy()
    _, b = next(iter(pipe))
    assert np.asarray(b["ok"]).all()
    a = forebay.attributes(ix.dataset)
    assert list(np.asarray(a["label"])) == [i % 4 for i in range(10)]


def test_tuples_take_names_and_workers_keep_the_order(tmp_path: Path) -> None:
    pytest.importorskip("torch")

    class Pairs:
        def __len__(self) -> int:
            return 40

        def __getitem__(self, i: int) -> tuple:
            return np.full(3, i, np.float32), i

    schema = {"x": writer.Tensor(np.float32, (3,)), "y": np.int64}
    ix = forebay.index.from_loader(str(tmp_path / "ds"), Pairs(), schema, names=["x", "y"], workers=2)
    plan = forebay.Plan(ix.dataset, global_batch_size=40, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(forebay.Pipeline(plan).tensor("x", forebay.DType.FLOAT32, (3,)).fields("y").to_numpy()))
    np.testing.assert_array_equal(b["x"][:, 0], np.arange(40))
    np.testing.assert_array_equal(b["y"], np.arange(40))


def test_random_samples_are_refused_with_the_generator_that_moved(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    class Jitter(Scans):
        def __getitem__(self, i: int) -> dict:
            s = super().__getitem__(i)
            s["volume"] = s["volume"] + torch.rand(1).item()
            return s

    with pytest.raises(ValueError, match=r"sample 0 gives other values for \['volume'\].*'torch'"):
        forebay.index.from_loader(str(tmp_path / "ds"), Jitter(), SCHEMA)


def test_iterables_are_checked_over_two_passes(tmp_path: Path) -> None:
    class Stream:
        def __init__(self, noisy: bool) -> None:
            self.noisy, self.calls = noisy, 0

        def __iter__(self):  # noqa: ANN204
            self.calls += 1
            for i in range(20):
                yield {"x": np.float32(i + (self.calls if self.noisy else 0)), "k": f"s{i}"}

    schema = {"x": np.float32, "k": str}
    ix = forebay.index.from_loader(str(tmp_path / "a"), Stream(False), schema, key="k")
    assert ix.rows == 20
    with pytest.raises(ValueError, match="other values for \\['x'\\] on a second pass"):
        forebay.index.from_loader(str(tmp_path / "b"), Stream(True), schema, key="k")
    once = iter([{"x": np.float32(1), "k": "a"}])
    with pytest.raises(ValueError, match="deterministic=True"):
        forebay.index.from_loader(str(tmp_path / "c"), once, schema, key="k")


def test_values_that_do_not_fit_name_the_sample(tmp_path: Path) -> None:
    class Bad(Scans):
        def __getitem__(self, i: int) -> dict:
            s = super().__getitem__(i)
            if i == 7:
                s["volume"] = np.zeros((2, 5), np.float32)
            return s

    with pytest.raises(ValueError, match=r"shape \(None, 4\).*sample 7"):
        forebay.index.from_loader(str(tmp_path / "ds"), Bad(), SCHEMA, check=0)
    with pytest.raises(ValueError, match="unknown"):
        forebay.index.from_loader(str(tmp_path / "e"), Scans(), {k: v for k, v in SCHEMA.items() if k != "raw"})
