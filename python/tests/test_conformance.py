"""One conformance suite for every executor, the fused ones included.

Each executor (image on the CPU and the GPU, image with fields, image with tensors, raw and
compressed tensors, fields, list fields alone and beside tensors, tokens, the Python stage, the
decode lanes (point clouds, npy arrays, a conversation's image tiles beside its token fields), Zarr
windows with their origins, audio, video with its audio, 3-D patches) runs the same checks on a
small dataset:

- slot alignment: every per-sample output has one entry per delivered sample, as its declaration
  says, and where the payload encodes its row (images, tensors, fields, decoded arrays, image tiles,
  windows) slot i of every output is row `batch["row"][i]`;
- valid prefix: under `Last.PARTIAL` an epoch delivers each planned sample once, the last step only
  its real ones, and every rank delivers the same number of steps;
- preview equals delivery: `batch_at` makes the batches the loop delivers, the epoch's tail
  included;
- resume: a checkpoint taken after a few steps continues with the batches of a straight run."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer
from forebay.options import Codec, DType

VLM = "HuggingFaceTB/SmolVLM-256M-Instruct"
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
media = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
ROWS = 10


def _host(v: Any) -> Any:
    if hasattr(v, "detach"):
        v = v.detach().cpu()
        if str(v.dtype) == "torch.bfloat16":
            v = v.float()
        return v.numpy()
    return v


class Data:
    """The datasets, built once per module."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._made: dict[str, str] = {}

    def get(self, name: str) -> str:
        if name not in self._made:
            d = self.root / name
            # A builder that skipped left its directory; it skips again.
            d.mkdir(exist_ok=True)
            self._made[name] = getattr(self, f"_{name}")(d)
        return self._made[name]

    @staticmethod
    def _images(d: Path) -> str:
        """Row i: a solid 10 * i PNG, a uid of 2**53 + i and a (2, 3) float32 tensor of i, in one
        table."""
        paths = []
        for i in range(ROWS):
            p = d / f"{i}.png"
            Image.fromarray(np.full((10 + i % 3, 12, 3), 10 * i, np.uint8)).save(p)
            paths.append(p)
        schema = {
            "image": writer.Blob(),
            "label": np.int64,
            "uid": np.int64,
            "t": writer.Tensor(DType.FLOAT32, (2, 3)),
        }
        writer.write(
            str(d / "ds"),
            schema,
            [
                {
                    "image": [p.read_bytes() for p in paths],
                    "label": list(range(ROWS)),
                    "uid": [2**53 + i for i in range(ROWS)],
                    "t": [np.full((2, 3), i, np.float32) for i in range(ROWS)],
                }
            ],
        )
        return str(d / "ds")

    @staticmethod
    def _tensors(d: Path) -> str:
        return Data._codec(d, Codec.RAW)

    @staticmethod
    def _fbzc(d: Path) -> str:
        return Data._codec(d, Codec.FBZC)

    @staticmethod
    def _codec(d: Path, codec: Codec) -> str:
        schema = {"t": writer.Tensor(DType.FLOAT32, (2, 3), codec=codec), "uid": np.int64}
        writer.write(
            str(d),
            schema,
            [
                {
                    "t": [np.full((2, 3), i, np.float32) for i in range(ROWS)],
                    "uid": [2**53 + i for i in range(ROWS)],
                }
            ],
        )
        return str(d)

    @staticmethod
    def _lists(d: Path) -> str:
        """Row i: a (2, 3) float32 tensor of i, a uid of 2**53 + i and a list of i % 3 values
        2**60 + i."""
        schema = {
            "t": writer.Tensor(DType.FLOAT32, (2, 3)),
            "uid": np.int64,
            "hist": writer.List(np.int64),
        }
        writer.write(
            str(d),
            schema,
            [
                {
                    "t": [np.full((2, 3), i, np.float32) for i in range(ROWS)],
                    "uid": [2**53 + i for i in range(ROWS)],
                    "hist": [_hist_of(i) for i in range(ROWS)],
                }
            ],
        )
        return str(d)

    @staticmethod
    def _clouds(d: Path) -> str:
        """Row i: a PLY point cloud of i % 4 points (i, k, -i) and a uid of 2**53 + i."""
        from test_decoders import cloud, ply

        writer.write(
            str(d),
            {"cloud": writer.Blob(), "uid": np.int64},
            [
                {
                    "cloud": [ply(cloud(i)) for i in range(ROWS)],
                    "uid": [2**53 + i for i in range(ROWS)],
                }
            ],
        )
        return str(d)

    @staticmethod
    def _arrays(d: Path) -> str:
        """Row i: `_array_of(i)` as raw rows (a ragged float32 tensor of rows of 4) and a uid of
        2**53 + i."""
        writer.write(
            str(d),
            {"emb": writer.Tensor(forebay.DType.FLOAT32, (None, 4)), "uid": np.int64},
            [{"emb": [_array_of(i) for i in range(ROWS)], "uid": [2**53 + i for i in range(ROWS)]}],
        )
        return str(d)

    @staticmethod
    def _chats(d: Path) -> str:
        """Row i: a conversation with i % 3 solid 10 * i images, tokenized by SmolVLM's processor
        (skipped without transformers or the processor)."""
        import json

        transformers = pytest.importorskip("transformers")
        try:
            processor = transformers.AutoProcessor.from_pretrained(VLM)
        except OSError as e:
            # No network and not in the cache.
            pytest.skip(f"{VLM}: {e}")
        with open(d / "chat.jsonl", "w") as f:
            for i in range(ROWS):
                paths = []
                for j in range(i % 3):
                    p = d / f"{i}-{j}.png"
                    Image.fromarray(np.full((20 + 7 * j, 24 + 5 * i, 3), 10 * i, np.uint8)).save(p)
                    paths.append(str(p))
                content = [{"type": "image"}] * len(paths) + [{"type": "text", "text": f"Row {i}."}]
                f.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": content},
                                {"role": "assistant", "content": [{"type": "text", "text": "Ok."}]},
                            ],
                            "images": paths,
                        }
                    )
                    + "\n"
                )
        forebay.ingest.tokenize(
            str(d / "ds"),
            str(d / "chat.jsonl"),
            processor,
            column=forebay.ingest.Chat(images="images"),
        )
        return str(d / "ds")

    @staticmethod
    def _windows(d: Path) -> str:
        """A Zarr v3 array whose value at (t, la, lo) is `_at(t, la, lo)`, in chunks the windows
        straddle; ROWS windows (5 along time, 2 along lat, 1 along lon, row-major)."""
        zarr = pytest.importorskip("zarr")

        store = str(d / "store.zarr")
        root = zarr.open_group(store, mode="w", zarr_format=3)
        a = root.create_array(
            "v",
            shape=(8, 6, 4),
            chunks=(4, 4, 4),
            dtype="float32",
            dimension_names=("time", "lat", "lon"),
        )
        a[:] = _at(*np.meshgrid(np.arange(8), np.arange(6), np.arange(4), indexing="ij"))
        forebay.index.zarr(str(d / "w"), store, "v")
        return str(d / "w")

    @staticmethod
    def _tokens(d: Path) -> str:
        from test_semantic_fixtures import _tokens_ds

        return _tokens_ds(d).dataset_dir

    @staticmethod
    def _sounds(d: Path) -> str:
        paths = []
        for i in range(4):
            p = str(d / f"{i}.wav")
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency={200 * (i + 1)}:sample_rate=16000:duration=0.5",
                    p,
                ],
                check=True,
            )
            paths.append(p)
        forebay.index.table(
            str(d / "ds"),
            {"audio": paths, "label": list(range(4))},
            file_columns={"audio": forebay.index.File()},
        )
        return str(d / "ds")

    @staticmethod
    def _videos(d: Path) -> str:
        paths = []
        for i in range(3):
            p = str(d / f"{i}.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=duration=1:size=64x48:rate=16",
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency={300 * (i + 1)}:sample_rate=16000:duration=1",
                    "-c:v",
                    "libx264",
                    "-g",
                    "8",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    p,
                ],
                check=True,
            )
            paths.append(p)
        forebay.index.table(
            str(d / "ds"),
            {"media": paths, "label": [0, 1, 2]},
            file_columns={"media": forebay.index.File()},
        )
        return str(d / "ds")

    @staticmethod
    def _volumes(d: Path) -> str:
        rng = np.random.default_rng(0)
        img = rng.integers(-1000, 1000, (20, 20, 20)).astype(np.int16)
        lab = np.zeros(img.shape, np.uint8)
        lab[5:10, 5:10, 5:10] = 1
        forebay.ingest.volumes(
            str(d / "vols"), [(img, lab, "case0"), (img[::-1].copy(), lab, "case1")], chunk=16
        )
        return str(d / "vols")


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Data:
    return Data(tmp_path_factory.mktemp("conformance"))


#: Each executor: (dataset, pipeline from a plan, device, per-slot payload checks).
Make = Callable[[forebay.Plan], forebay.Pipeline]


def _solid(b: dict[str, Any]) -> None:
    rows = np.asarray(b["row"])
    img = np.asarray(b["image"])
    for i, r in enumerate(rows):
        assert (img[i] == 10 * r).all(), (i, r)


def _uid(b: dict[str, Any]) -> None:
    np.testing.assert_array_equal(np.asarray(b["uid"]), 2**53 + np.asarray(b["row"]))


def _tensor(b: dict[str, Any]) -> None:
    rows = np.asarray(b["row"])
    t = np.asarray(b["t"])
    for i, r in enumerate(rows):
        assert (t[i] == r).all(), (i, r)


def _hist_of(i: int) -> list[int]:
    return [2**60 + i] * (i % 3)


def _hist(b: dict[str, Any]) -> None:
    off = np.asarray(b[forebay.keys.offsets_of("hist")])
    for i, r in enumerate(np.asarray(b["row"]).tolist()):
        assert np.asarray(b["hist"])[off[i] : off[i + 1]].tolist() == _hist_of(r), (i, r)


def _clouds(b: dict[str, Any]) -> None:
    from test_decoders import cloud

    off = np.asarray(b[forebay.keys.offsets_of("cloud")])
    for i, r in enumerate(np.asarray(b["row"]).tolist()):
        np.testing.assert_array_equal(np.asarray(b["cloud"])[off[i] : off[i + 1]], cloud(r))


def _array_of(i: int) -> np.ndarray:
    """Row i's array: i % 3 rows of 4 float32 values, 100 * i + k at flat index k."""
    return (np.arange(4 * (i % 3), dtype=np.float32) + 100 * i).reshape(-1, 4)


def _arrays(b: dict[str, Any]) -> None:
    off = np.asarray(b[forebay.keys.offsets_of("emb")])
    for i, r in enumerate(np.asarray(b["row"]).tolist()):
        np.testing.assert_array_equal(np.asarray(b["emb"])[off[i] : off[i + 1]], _array_of(r))


def _patches_of(b: dict[str, Any]) -> None:
    """Row r's slot: r % 3 images, their patches and overviews all of the solid 10 * r."""
    patches = np.asarray(b[forebay.keys.offsets_of("patches")])
    images = np.asarray(b[forebay.keys.offsets_of("overview")])
    counts = np.asarray(b["image_patches"])
    assert np.asarray(b["overview"]).shape[1:] == (3, 32, 48)
    for i, r in enumerate(np.asarray(b["row"]).tolist()):
        own = slice(images[i], images[i + 1])
        assert images[i + 1] - images[i] == r % 3, (i, r)
        assert counts[own].sum() == patches[i + 1] - patches[i], (i, r)
        assert (np.asarray(b["patches"])[patches[i] : patches[i + 1]] == 10 * r).all(), (i, r)
        assert (np.asarray(b["overview"])[own] == 10 * r).all(), (i, r)


def _at(t: Any, la: Any, lo: Any) -> Any:
    return (10000 * t + 100 * la + lo).astype(np.float32)


def _window(b: dict[str, Any]) -> None:
    """Row r's slot: the window at (r // 2, 3 * (r % 2), 0), its origin fields and its values from
    it."""
    v = np.asarray(b["v"])
    for i, r in enumerate(np.asarray(b["row"]).tolist()):
        t, la = r // 2, 3 * (r % 2)
        assert (int(b["origin_time"][i]), int(b["origin_lat"][i]), int(b["origin_lon"][i])) == (
            t,
            la,
            0,
        ), (i, r)
        np.testing.assert_array_equal(
            v[i],
            _at(
                *np.meshgrid(
                    np.arange(t, t + 4), np.arange(la, la + 3), np.arange(4), indexing="ij"
                )
            ),
        )


def _image(p: forebay.Plan, *more: Any) -> forebay.Pipeline:
    return forebay.Pipeline(p, forebay.Image(), *more).transform(
        forebay.RandomResizedCrop(8), forebay.HFlip()
    )


T = forebay.Tensor("t", dtype=DType.FLOAT32, shape=(2, 3))
CHAT = forebay.ingest.Chat
EXECUTORS: dict[str, tuple[str, Make, list[Callable[[dict[str, Any]], None]], int]] = {
    # name: (dataset, pipeline, payload checks, global batch)
    "image": ("images", _image, [_solid], 4),
    "image+fields": ("images", lambda p: _image(p, forebay.Fields("uid")), [_solid, _uid], 4),
    "image+tensor": ("images", lambda p: _image(p, T), [_solid, _tensor], 4),
    "tensor-raw": (
        "tensors",
        lambda p: forebay.Pipeline(p, T, forebay.Fields("uid")),
        [_tensor, _uid],
        4,
    ),
    "tensor-fbzc": ("fbzc", lambda p: forebay.Pipeline(p, T), [_tensor], 4),
    "fields": ("tensors", lambda p: forebay.Pipeline(p, forebay.Fields("uid")), [_uid], 4),
    "fields-lists": (
        "lists",
        lambda p: forebay.Pipeline(p, forebay.Fields("uid", "hist")),
        [_uid, _hist],
        4,
    ),
    "tensor+lists": (
        "lists",
        lambda p: forebay.Pipeline(p, T, forebay.Fields("hist")),
        [_tensor, _hist],
        4,
    ),
    "pointcloud": (
        "clouds",
        lambda p: forebay.Pipeline(
            p, forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud")), forebay.Fields("uid")
        ),
        [_clouds, _uid],
        4,
    ),
    "npy": (
        "arrays",
        lambda p: forebay.Pipeline(p, forebay.Tensor("emb"), forebay.Fields("uid")),
        [_arrays, _uid],
        4,
    ),
    "chat_images": (
        "chats",
        lambda p: forebay.Pipeline(
            p,
            forebay.Image(CHAT.IMAGES, name="patches", select=forebay.Patches()),
            forebay.Image(CHAT.IMAGES, name="overview"),
            forebay.Fields(*CHAT.COLUMNS),
        ).transform(forebay.Resize((32, 48)), columns=["overview"]),
        [_patches_of],
        4,
    ),
    "zarr": (
        "windows",
        lambda p: forebay.Pipeline(
            p, forebay.Tensor("v"), forebay.Fields("origin_time", "origin_lat", "origin_lon")
        ),
        [_window],
        4,
    ),
    "python": (
        "images",
        lambda p: forebay.Pipeline(
            p, forebay.Python(lambda s: {"r": np.int64(s["row"])}, columns=())
        ),
        [lambda b: np.testing.assert_array_equal(np.asarray(b["r"]), np.asarray(b["row"]))],
        4,
    ),
    "tokens": ("tokens", lambda p: forebay.Pipeline(p, forebay.Tokens()), [], 4),
    "audio": ("sounds", lambda p: forebay.Pipeline(p, forebay.Audio(rate=8000)), [], 2),
    "video": (
        "videos",
        lambda p: forebay.Pipeline(
            p, forebay.Video(audio=forebay.ClipAudio(rate=8000, seconds=0.25))
        ),
        [],
        2,
    ),
    "patches": (
        "volumes",
        lambda p: forebay.Pipeline(
            p,
            forebay.Tensor("image", role=forebay.Role.IMAGE),
            forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
        ),
        [],
        2,
    ),
}
#: The plan's units of each case (rows otherwise).
UNITS: dict[str, Any] = {
    "zarr": forebay.Patches((4, 3, 4), at=forebay.Grid(stride=(1, 3, 4))),
    "tokens": forebay.TokenWindows(16),
    "audio": forebay.Spans(seconds=0.25),
    "video": forebay.Clips(frames=2),
    "patches": forebay.Patches((8, 8, 8), per_row=1, at=forebay.Foreground("label")),
}
MEDIA = {"audio", "video"}
CASES = [
    pytest.param(
        name,
        dev,
        marks=([media] if name in MEDIA else []) + ([gpu] if dev == "cuda" else []),
        id=f"{name}-{dev}",
    )
    for name in EXECUTORS
    for dev in ("cpu", "cuda")
    if not (dev == "cuda" and name in ("fields", "fields-lists", "python"))
]


def _pipe(
    data: Data,
    name: str,
    device: str,
    world: int = 1,
    rank: int = 0,
    last: forebay.Last = forebay.Last.PARTIAL,
) -> forebay.Pipeline:
    ds, make, _, batch = EXECUTORS[name]
    plan = forebay.Plan(
        forebay.Dataset(data.get(ds)),
        global_batch_size=batch * world,
        seed=3,
        last=last,
        world_size=world,
        rank=rank,
        units=UNITS.get(name, forebay.Rows()),
    )
    pipe = make(plan)
    return pipe.to_numpy() if device == "cpu" else pipe.to_torch("cuda:0")


def _batches(gen: Any, n: int | None = None) -> list[tuple[int, dict[str, Any]]]:
    out = []
    try:
        for step, b in gen:
            out.append((step, {k: _host(v) for k, v in b.items()}))
            if n is not None and len(out) == n:
                break
    finally:
        gen.close()
    return out


def _same(a: dict[str, Any], b: dict[str, Any], what: str) -> None:
    assert a.keys() == b.keys(), what
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, np.ndarray):
            np.testing.assert_array_equal(va, vb, err_msg=f"{what}: {k}")
        else:
            assert va == vb, f"{what}: {k}"


@pytest.mark.parametrize(("name", "device"), CASES)
def test_slots_are_aligned_and_the_valid_prefix_is_delivered(
    data: Data, name: str, device: str
) -> None:
    from forebay._outputs import validate

    counts = []
    for rank in range(2):
        pipe = _pipe(data, name, device, world=2, rank=rank)
        outputs = pipe._outputs()
        got = _batches(pipe.epoch(0))
        assert len(got) == pipe.plan.steps(0)
        counts.append(len(got))
        for _, b in got:
            assert validate(outputs, b) == [], name
            for check in EXECUTORS[name][2]:
                check(b)
    assert counts[0] == counts[1], "the ranks deliver different step counts"
    # One rank: each planned sample once (rows plans), the tail trimmed to its real samples.
    pipe = _pipe(data, name, device)
    got = _batches(pipe.epoch(0))
    if name not in ("tokens", "audio", "video", "patches"):
        rows = np.concatenate([np.asarray(b["row"]) for _, b in got])
        assert sorted(rows.tolist()) == list(range(ROWS)), rows


@pytest.mark.parametrize(("name", "device"), CASES)
def test_preview_equals_delivery(data: Data, name: str, device: str) -> None:
    pipe = _pipe(data, name, device)
    got = _batches(pipe.epoch(0))
    for step in sorted({0, len(got) - 1}):
        _same(
            got[step][1], {k: _host(v) for k, v in pipe.batch_at(step).items()}, f"batch_at({step})"
        )


@pytest.mark.parametrize(("name", "device"), CASES)
def test_a_checkpoint_resumes_the_straight_batches(data: Data, name: str, device: str) -> None:
    straight = _batches(_pipe(data, name, device, last=forebay.Last.WRAP).steps(), 5)
    first = _pipe(data, name, device, last=forebay.Last.WRAP)
    _batches(first.steps(), 2)
    state = first.state_dict()
    again = _pipe(data, name, device, last=forebay.Last.WRAP)
    again.load_state_dict(state)
    resumed = _batches(again.steps(), 3)
    assert [s for s, _ in resumed] == [s for s, _ in straight[2:]]
    for (s, a), (_, b) in zip(resumed, straight[2:]):
        _same(a, b, f"resumed step {s}")
