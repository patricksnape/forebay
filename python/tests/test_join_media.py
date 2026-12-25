"""Audio joins the other sources of its rows and of its spans, through the one coordinator.

The other sources of its rows are images, tensors, decoded and raw byte columns; of its spans, a
span's row's tensors. Each joined output is checked against its source decoded alone, slot by slot;
a clip that fails to decode is replaced, whole, by another example of its batch in every source.

Row r holds an image of grey level r, a 16 kHz tone of 0.2 + 0.05 * (r % 4) seconds, a tensor of
value r and a label r. The clips of BAD rows of the `failed` dataset are garbage of the same
length."""

from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

ROWS, BAD = 16, (3, 10)


def _wav(path: Path, r: int) -> None:
    k = int(16000 * (0.2 + 0.05 * (r % 4)))
    t = np.arange(k) / 16000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.sin(2 * np.pi * 100 * (r + 1) * t) * 8000).astype("<i2").tobytes())


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """The clean and the failed dataset."""
    out = []
    for name in ("clean", "failed"):
        d = tmp_path_factory.mktemp(f"join-media-{name}")
        table: dict[str, list[Any]] = {"image": [], "audio": [], "raw": [], "duration": []}
        for r in range(ROWS):
            img, snd, raw = d / f"{r}.png", d / f"{r}.wav", d / f"{r}.bin"
            Image.new("RGB", (12, 12), (r, r, r)).save(img)
            _wav(snd, r)
            raw.write_bytes(np.array([r], np.int32).tobytes())
            table["image"].append(str(img))
            table["audio"].append(str(snd))
            table["raw"].append(str(raw))
            table["duration"].append(0.2 + 0.05 * (r % 4))
        forebay.index.table(
            str(d / "ds"),
            table,
            file_columns={c: forebay.index.File() for c in ("image", "audio", "raw")},
        )
        if name == "failed":
            for r in BAD:
                p = Path(table["audio"][r])
                n = p.stat().st_size
                p.write_bytes((b"RIFF" + bytes(range(256)) * (n // 256 + 1))[:n])
        out.append(str(d / "ds"))
    return out[0], out[1]


def _host(v: Any) -> np.ndarray:
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v)


def _plan(ds: str, **kw: Any) -> forebay.Plan:
    return forebay.Plan(forebay.Dataset(ds), global_batch_size=4, seed=5, **kw)


def _steps(p: forebay.Pipeline, device: str, epochs: int = 2) -> list[tuple[int, dict[str, Any]]]:
    p = p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")
    return [
        (s, {k: _host(v) if hasattr(v, "shape") else v for k, v in b.items()})
        for e in range(epochs)
        for s, b in p.epoch(e)
    ]


RAW = forebay.Tensor("raw", dtype=forebay.DType.INT32, shape=(1,))


def _audio(ds: str, *sources: Any, seconds: float | None = None, **plan: Any) -> forebay.Pipeline:
    """The audio of the rows (or of `seconds` spans of them), and `sources` beside it."""
    units = forebay.Rows() if seconds is None else forebay.Spans(seconds=seconds)
    return forebay.Pipeline(_plan(ds, units=units, **plan), forebay.Audio(rate=16000), *sources)


@pytest.mark.parametrize("device", DEVICES)
def test_audio_joins_images_and_tensors_of_its_rows(media: tuple[str, str], device: str) -> None:
    """Every joined output of each step equals its source read alone over the same plan."""
    ds = media[0]
    joined = _steps(_audio(ds, forebay.Image(), RAW).transform(forebay.Resize((12, 12))), device)
    audio = _steps(_audio(ds), device)
    image = _steps(
        forebay.Pipeline(_plan(ds), forebay.Image()).transform(forebay.Resize((12, 12))), device
    )
    assert [s for s, _ in joined] == [s for s, _ in audio] == [s for s, _ in image]
    for (_, j), (_, a), (_, i) in zip(joined, audio, image):
        for k in ("row", "position", "epoch"):
            np.testing.assert_array_equal(j[k], a[k], err_msg=k)
            np.testing.assert_array_equal(j[k], i[k], err_msg=k)
        np.testing.assert_array_equal(j["audio"], a["audio"])
        np.testing.assert_array_equal(j["length"], a["length"])
        np.testing.assert_array_equal(j["image"], i["image"])
        np.testing.assert_array_equal(j["raw"].reshape(-1), j["row"])
        np.testing.assert_array_equal(j["image"][:, 0, 0, 0], j["row"])
        assert j["failures"] == 0


@pytest.mark.parametrize("device", DEVICES)
def test_a_failed_clip_is_replaced_whole_in_every_source(
    media: tuple[str, str], device: str
) -> None:
    """A clip that fails to decode is replaced by another example of its step in every source.

    The audio, the image and the tensor alike: the slot's every output is its donor's, as the clean
    run delivers the donor."""

    def run(ds: str) -> list[tuple[int, dict[str, Any]]]:
        return _steps(
            _audio(ds, forebay.Image(), RAW, shuffle=forebay.Shuffle.NONE).transform(
                forebay.Resize((12, 12))
            ),
            device,
        )

    clean, failed = run(media[0]), run(media[1])
    assert len(clean) == len(failed)
    total = 0
    for (s0, a), (s1, b) in zip(clean, failed):
        assert s0 == s1
        src = list(range(len(a["row"])))
        for slot, j in b["replaced"]:
            src[slot] = j
        assert (set(a["row"].tolist()) & set(BAD) != set()) == (src != list(range(len(src))))
        assert not set(b["row"].tolist()) & set(BAD)
        idx = np.asarray(src)
        for k in ("length", "image", "raw", "row", "position", "epoch"):
            np.testing.assert_array_equal(b[k], a[k][idx], err_msg=k)
        # (a batch is as long as its longest clip: a replaced clip's batch may be shorter)
        for i, n in enumerate(b["length"].tolist()):
            np.testing.assert_array_equal(b["audio"][i, :n], a["audio"][src[i], :n])
            assert not b["audio"][i, n:].any()
        total += int(b["failures"])
    assert total == 2 * len(BAD)


@pytest.mark.parametrize("device", DEVICES)
def test_audio_spans_join_their_rows_tensors(media: tuple[str, str], device: str) -> None:
    """A span of audio (`Spans(seconds=)`) joins its row's tensor.

    The span is the one the audio reads alone, the tensor its row's."""
    ds = media[0]
    joined = _steps(_audio(ds, RAW, seconds=0.1), device)
    alone = _steps(_audio(ds, seconds=0.1), device)
    for (_, j), (_, a) in zip(joined, alone):
        np.testing.assert_array_equal(j["row"], a["row"])
        np.testing.assert_array_equal(j["audio"], a["audio"])
        np.testing.assert_array_equal(j["raw"].reshape(-1), j["row"])


def test_audio_beside_other_sources_refuses_buckets_budgets_and_windows(
    media: tuple[str, str],
) -> None:
    ds = media[0]
    for plan in (
        {"batching": forebay.Buckets(seconds=(0.3,))},
        {"shuffle": forebay.StorageWindow(reuse=1)},
    ):
        with pytest.raises(ValueError, match="fixed number of clips per step"):
            next(_audio(ds, RAW, **plan).to_numpy().steps())
