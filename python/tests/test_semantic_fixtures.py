"""Semantic fixtures: what the token, tensor, fields and image paths deliver, pinned by golden
digests.

Each case runs a small dataset through a pipeline and digests, step by step, every delivered key:
logical rows and positions, draw keys, payload bytes, offsets (`cu_seqlens`), masks and failure
counts, plus the checkpoint after a few steps. The digests are recorded in `GOLDEN`; a change to
what any of these paths delivers changes a digest. The same cases check that previews (`item_at`,
`batch_at`, `Plan.view`) agree with delivery, tails included, that a checkpoint resumes the same
batches, and that the digests do not depend on runtime tuning (threads, look-ahead).

`python test_semantic_fixtures.py` prints the digests of the installed build, to record them."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from _corrupt import corrupt_arrays
from forebay import writer
from forebay.options import Codec, DType

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)

# --- datasets


def _megatron(path: Path, ids: np.ndarray, docs: list[int]) -> None:
    """A Megatron .bin / .idx pair (index version 1) of `ids` split into documents of `docs`
    tokens."""
    path.with_suffix(".bin").write_bytes(ids.tobytes())
    lens = np.asarray(docs, np.int32)
    ptrs = np.concatenate([[0], np.cumsum(lens[:-1].astype(np.int64) * ids.itemsize)]).astype(
        np.int64
    )
    head = (
        b"MMIDIDX\x00\x00"
        + struct.pack("<Q", 1)
        + bytes([8])
        + struct.pack("<QQ", len(docs), len(docs) + 1)
    )
    doc_idx = np.arange(len(docs) + 1, dtype=np.int64)
    path.with_suffix(".idx").write_bytes(head + lens.tobytes() + ptrs.tobytes() + doc_idx.tobytes())


def _tokens_ds(root: Path) -> forebay.Dataset:
    """Two Megatron files of documents of 3 to 30 tokens (uint16 ids)."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for name, n_docs, base in (("a", 23, 0), ("b", 17, 20000)):
        lens = [int(x) for x in rng.integers(3, 31, n_docs)]
        ids = ((base + np.arange(sum(lens))) % 60000).astype(np.uint16)
        _megatron(root / name, ids, lens)
    return forebay.index.tokens(str(root / "ds"), str(root / "*.bin")).dataset


def _ramp(i: int) -> np.ndarray:
    return np.arange(48, dtype=np.float32).reshape(4, 12) * 0.25 + i


def _ragged(i: int) -> np.ndarray:
    return np.full((1 + i % 5, 3), i, np.int16)


TENSOR_ROWS = 20


def _tensor_ds(root: Path, codec: Codec, corrupt: bool = False) -> forebay.Dataset:
    """A fixed float32 (4, 12) column and a ragged int16 (1..5, 3) column.

    With `corrupt`, the ragged arrays of 4 and 5 rows are garbage."""
    schema = {
        "fixed": writer.Tensor(DType.FLOAT32, (4, 12), codec=codec),
        "rag": writer.Tensor(DType.INT16, (None, 3), codec=codec),
    }
    batch = {
        "fixed": [_ramp(i) for i in range(TENSOR_ROWS)],
        "rag": [_ragged(i) for i in range(TENSOR_ROWS)],
    }
    bad = tuple(i for i in range(TENSOR_ROWS) if corrupt and i % 5 >= 3)
    with corrupt_arrays("rag", bad):
        writer.write(str(root), schema, [batch])
    return forebay.Dataset(str(root))


FIELD_ROWS = 10
_FIELDS = {
    "t": writer.Blob(),
    "id_": np.int64,
    "small": np.int32,
    "f32": np.float32,
    "flag": np.bool_,
}


def _fields_ds(root: Path) -> forebay.Dataset:
    """Integer ids past 2**53 with nulls, a small int, a float and a nullable bool."""
    rows = [
        {
            "t": b"x",
            "id_": None if i % 4 == 3 else 2**53 + i,
            "small": -3 + i,
            "f32": 0.5 + i,
            "flag": None if i % 3 == 2 else i % 2 == 0,
        }
        for i in range(FIELD_ROWS)
    ]
    return forebay.ingest.from_loader(str(root), rows, _FIELDS).dataset


IMAGES = 12


def _image_ds(root: Path) -> forebay.Dataset:
    """PNG images (lossless: the decoded pixels are exact on any build) in two class folders, sizes
    vary."""
    from PIL import Image

    rng = np.random.default_rng(3)
    for i in range(IMAGES):
        d = root / "img" / ("cat" if i % 2 else "dog")
        d.mkdir(parents=True, exist_ok=True)
        h, w = 24 + 2 * (i % 4), 32 + 4 * (i % 3)
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(d / f"{i:02d}.png")
    return forebay.index.files(
        str(root / "ds"), str(root / "img/**/*.png"), fields_from_path=forebay.index.IMAGE_FOLDER
    ).dataset


# --- digests


def _host(v: Any) -> Any:
    """A batch value on the host: NumPy for arrays and tensors, the value for scalars."""
    if hasattr(v, "detach"):
        v = v.detach().cpu()
        if str(v.dtype) == "torch.bfloat16":
            v = v.view(dtype=__import__("torch").int16)
        return v.numpy()
    return v


def _digest_value(h: Any, k: str, v: Any) -> None:
    v = _host(v)
    h.update(k.encode() + b"\0")
    if isinstance(v, np.ndarray):
        a = np.ascontiguousarray(v)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    else:
        h.update(json.dumps(v, default=str).encode())


def _batch_digest(b: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(b):
        _digest_value(h, k, b[k])
    return h.hexdigest()[:16]


def _take(gen: Iterator[tuple[int, dict[str, Any]]], n: int) -> list[tuple[int, dict[str, Any]]]:
    out = []
    try:
        for step, b in gen:
            out.append((step, {k: _host(v) for k, v in b.items()}))
            if len(out) == n:
                break
    finally:
        gen.close()  # type: ignore[attr-defined]
    return out


def _run(pipe: forebay.Pipeline, epochs: int = 2) -> list[tuple[int, dict[str, Any]]]:
    """Every batch of the first `epochs` epochs."""
    out = []
    for e in range(epochs):
        out += _take(pipe.epoch(e), 10**6)
    return out


def _state(pipe: forebay.Pipeline) -> dict[str, Any]:
    """The checkpoint's layout and progress (the fingerprint has its own tests)."""
    s = pipe.state_dict()
    return {k: s[k] for k in ("step", "ranks", "rank") if k in s}  # type: ignore[literal-required]


def _record(
    pipe: forebay.Pipeline, epochs: int = 2, k: int = 3
) -> tuple[str, list[tuple[int, dict[str, Any]]]]:
    """`(digest, delivered)`: the digest of every batch of `epochs` epochs and of the checkpoint
    after `k` steps."""
    got = _run(pipe, epochs)
    gen = pipe.steps()
    _take(gen, k)
    rec = {"steps": [(s, _batch_digest(b)) for s, b in got], "state": _state(pipe)}
    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16], got


# --- cases

TOKEN_SHUFFLES: dict[str, Callable[[], Any]] = {
    "none": lambda: forebay.Shuffle.NONE,
    "global": lambda: forebay.Shuffle.GLOBAL,
    "blocks": lambda: forebay.Blocks(8, 2),
}
LASTS = {"wrap": forebay.Last.WRAP, "drop": forebay.Last.DROP, "partial": forebay.Last.PARTIAL}
_DOCS = forebay.Documents(cu_seqlens=True, segment_ids=True, position_ids=True)


def token_pipe(
    ds: forebay.Dataset,
    shuffle: str,
    mode: str,
    last: str,
    world: int = 1,
    rank: int = 0,
    tuning: forebay.Tuning | None = None,
) -> forebay.Pipeline:
    units = (
        forebay.TokenWindows(16)
        if mode == "padded"
        else forebay.TokenWindows(15, packing=forebay.DocumentPacking(pad_id=7))
    )
    plan = forebay.Plan(
        ds,
        global_batch_size=4 * world,
        seed=11,
        shuffle=TOKEN_SHUFFLES[shuffle](),
        last=LASTS[last],
        world_size=world,
        rank=rank,
        units=units,
    )
    tokens = (
        forebay.Tokens(documents=_DOCS)
        if mode == "padded"
        else forebay.Tokens(documents=forebay.Documents(cu_seqlens=True), loss_mask=True)
    )
    return forebay.Pipeline(plan, tokens).to_numpy(tuning=tuning)


def tensor_pipe(
    ds: forebay.Dataset,
    shuffle: str,
    last: str,
    rag_rows: int = 5,
    tuning: forebay.Tuning | None = None,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        ds, global_batch_size=6, seed=5, shuffle=TOKEN_SHUFFLES[shuffle](), last=LASTS[last]
    )
    return forebay.Pipeline(
        plan,
        forebay.Tensor("fixed", dtype=DType.FLOAT32, shape=(4, 12)),
        forebay.Tensor("rag", dtype=DType.INT16, shape=(None, 3), pad=rag_rows),
    ).to_numpy(tuning=tuning)


def fields_pipe(ds: forebay.Dataset, last: str) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=4, seed=2, last=LASTS[last])
    return forebay.Pipeline(plan, forebay.Fields("id_", "small", "f32", "flag")).to_numpy()


def image_pipe(
    ds: forebay.Dataset, last: str, tuning: forebay.Tuning | None = None, device: str | None = None
) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=5, seed=9, last=LASTS[last])
    p = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(
        forebay.RandomResizedCrop(16), forebay.HFlip()
    )
    return p.to_torch(device, tuning=tuning) if device else p.to_numpy(tuning=tuning)


TOKEN_CASES = [
    f"tokens-{s}-{m}-{t}" for s in TOKEN_SHUFFLES for m in ("padded", "packed") for t in LASTS
]
TENSOR_CASES = [
    f"tensor-{c}-{s}-{t}" for c in ("raw", "fbzc") for s in ("none", "global") for t in LASTS
]
FIELD_CASES = [f"fields-{t}" for t in LASTS]
IMAGE_CASES = [f"image-{t}" for t in LASTS]
EXTRA_CASES = [
    "tokens-global-packed-partial-rank1",
    "tensor-raw-global-wrap-failures",
    "tensor-fbzc-global-wrap-failures",
]


class Data:
    """The fixture datasets, built once per session."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._made: dict[str, forebay.Dataset] = {}

    def get(self, name: str) -> forebay.Dataset:
        if name not in self._made:
            d = self.root / name
            self._made[name] = {
                "tokens": lambda: _tokens_ds(d),
                "raw": lambda: _tensor_ds(d, Codec.RAW),
                "fbzc": lambda: _tensor_ds(d, Codec.FBZC),
                "raw-corrupt": lambda: _tensor_ds(d, Codec.RAW, corrupt=True),
                "fbzc-corrupt": lambda: _tensor_ds(d, Codec.FBZC, corrupt=True),
                "fields": lambda: _fields_ds(d),
                "image": lambda: _image_ds(d),
            }[name]()
        return self._made[name]


def make(data: Data, case: str, tuning: forebay.Tuning | None = None) -> forebay.Pipeline:
    parts = case.split("-")
    kind = parts[0]
    if kind == "tokens":
        world, rank = (2, 1) if case.endswith("rank1") else (1, 0)
        return token_pipe(data.get("tokens"), parts[1], parts[2], parts[3], world, rank, tuning)
    if kind == "tensor":
        failures = case.endswith("failures")
        ds = data.get(parts[1] + ("-corrupt" if failures else ""))
        return tensor_pipe(ds, parts[2], parts[3], 3 if failures else 5, tuning)
    if kind == "fields":
        return fields_pipe(data.get("fields"), parts[1])
    return image_pipe(data.get("image"), parts[1], tuning)


GOLDEN: dict[str, str] = {
    "tokens-none-padded-wrap": "bb8d241c680fd322",
    "tokens-none-padded-drop": "0c2cda7ec6a88a41",
    "tokens-none-padded-partial": "71b4f489451ad7a9",
    "tokens-none-packed-wrap": "ca67ef1822b73871",
    "tokens-none-packed-drop": "ca67ef1822b73871",
    "tokens-none-packed-partial": "ca67ef1822b73871",
    "tokens-global-padded-wrap": "3ea31ae47c828407",
    "tokens-global-padded-drop": "2418593d46e182fa",
    "tokens-global-padded-partial": "40f78a3b55944c86",
    "tokens-global-packed-wrap": "0962c344695f683e",
    "tokens-global-packed-drop": "0962c344695f683e",
    "tokens-global-packed-partial": "0962c344695f683e",
    "tokens-blocks-padded-wrap": "4c019bd005162466",
    "tokens-blocks-padded-drop": "3ad0ed78a4153cfe",
    "tokens-blocks-padded-partial": "1b1afd1c5b0a2677",
    "tokens-blocks-packed-wrap": "8656a7faaec7d169",
    "tokens-blocks-packed-drop": "2cb61c1ba7a77298",
    "tokens-blocks-packed-partial": "1044442869f68490",
    "tensor-raw-none-wrap": "b33090c1dd64e54f",
    "tensor-raw-none-drop": "a65f6bfe43d5d383",
    "tensor-raw-none-partial": "5e6f223b957a29f1",
    "tensor-raw-global-wrap": "cbe684d0b023b5ea",
    "tensor-raw-global-drop": "9ed143963ea4d62d",
    "tensor-raw-global-partial": "76ed9f9ae91ec172",
    "tensor-fbzc-none-wrap": "b33090c1dd64e54f",
    "tensor-fbzc-none-drop": "a65f6bfe43d5d383",
    "tensor-fbzc-none-partial": "5e6f223b957a29f1",
    "tensor-fbzc-global-wrap": "cbe684d0b023b5ea",
    "tensor-fbzc-global-drop": "9ed143963ea4d62d",
    "tensor-fbzc-global-partial": "76ed9f9ae91ec172",
    "fields-wrap": "8b03a6b24451ec02",
    "fields-drop": "c573985e93a33ef2",
    "fields-partial": "76c602e13d7446a5",
    "image-wrap": "daf024a0a32970e3",
    "image-drop": "c1f86e66595654e1",
    "image-partial": "1f2719270f41d92d",
    "tokens-global-packed-partial-rank1": "78b76d2ee29df2b4",
    "tensor-raw-global-wrap-failures": "d4f7708ef418d11b",
    "tensor-fbzc-global-wrap-failures": "d4f7708ef418d11b",
}


@pytest.fixture(scope="session")
def data(tmp_path_factory: pytest.TempPathFactory) -> Data:
    return Data(tmp_path_factory.mktemp("fixtures"))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "case", TOKEN_CASES + TENSOR_CASES + FIELD_CASES + IMAGE_CASES + EXTRA_CASES
)
def test_delivery_matches_the_golden_digest(data: Data, case: str) -> None:
    digest, got = _record(make(data, case))
    assert got, case
    assert digest == GOLDEN[case], f"{case}: delivered {digest}, recorded {GOLDEN[case]}"


def _same(a: dict[str, Any], b: dict[str, Any], keys: Any = None) -> None:
    for k in keys or a:
        va, vb = _host(a[k]), _host(b[k])
        if isinstance(va, np.ndarray):
            np.testing.assert_array_equal(va, vb, err_msg=k)
        else:
            assert va == vb, k


@pytest.mark.parametrize(
    "case",
    [
        "tokens-global-padded-partial",
        "tokens-blocks-packed-partial",
        "tokens-none-padded-wrap",
        "tokens-global-packed-drop",
        "tensor-raw-global-partial",
        "tensor-fbzc-none-wrap",
        "fields-partial",
        "image-partial",
        "image-drop",
    ],
)
def test_previews_agree_with_delivery_tails_included(data: Data, case: str) -> None:
    pipe = make(data, case)
    got = _run(pipe)
    steps0 = pipe.plan.steps(0)
    # batch_at: the first step and epoch 0's tail.
    for step in (0, steps0 - 1, steps0):
        _same(dict(got[step][1]), {k: _host(v) for k, v in pipe.batch_at(step).items()})
    # item_at: the first sample, the last sample of epoch 0 (in a tail step) and one in epoch 1.
    tail = got[steps0 - 1][1]
    for step, slot in ((0, 0), (steps0 - 1, len(tail["position"]) - 1), (steps0, 1)):
        b = got[step][1]
        item = pipe.item_at(int(b["position"][slot]))
        assert item["step"] == step
        want = pipe._sample_of(b, slot)
        _same(want, item, [k for k in want if k != "step"])
    # Plan.view: the rows and positions delivered, step by step (a partial tail's padding dropped).
    if not case.startswith("fields"):
        view = pipe.view(steps=len(got), start=0).samples
        rows = np.concatenate([b["row"] for _, b in got])
        pos = np.concatenate([b["position"] for _, b in got])
        if "valid" not in got[0][1] and case.endswith("partial"):
            n = sum(len(b["position"]) for _, b in got)
            assert len(view["position"]) <= n
        np.testing.assert_array_equal(np.asarray(view["position"]), pos[: len(view["position"])])
        np.testing.assert_array_equal(np.asarray(view["row"]), rows[: len(view["row"])])


def test_a_packed_samples_offsets_and_mask_are_its_slice(data: Data) -> None:
    pipe = make(data, "tokens-global-packed-partial")
    _, b = _take(pipe.steps(), 1)[0]
    cu, seq = np.asarray(b["cu_seqlens"]), 15
    for slot in range(len(b["position"])):
        item = pipe.item_at(int(b["position"][slot]))
        own = np.asarray(item["cu_seqlens"])
        assert own[0] == 0 and own[-1] == seq
        np.testing.assert_array_equal(
            own + slot * seq, cu[(cu >= slot * seq) & (cu <= (slot + 1) * seq)]
        )
        np.testing.assert_array_equal(np.asarray(item["loss_mask"]), b["loss_mask"][slot])
        assert item["max_seqlen"] == int(np.diff(own).max())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "case",
    [
        "tokens-blocks-padded-partial",
        "tokens-global-packed-wrap",
        "tensor-fbzc-global-drop",
        "fields-wrap",
        "image-wrap",
        "tensor-raw-global-wrap-failures",
    ],
)
def test_a_checkpoint_resumes_the_same_batches(data: Data, case: str) -> None:
    pipe = make(data, case)
    straight = _take(pipe.steps(), 7)
    first = make(data, case)
    _take(first.steps(), 4)
    state = first.state_dict()
    again = make(data, case)
    again.load_state_dict(state)
    resumed = _take(again.steps(), 3)
    assert [s for s, _ in resumed] == [s for s, _ in straight[4:]]
    for (_, a), (_, b) in zip(resumed, straight[4:]):
        assert _batch_digest(a) == _batch_digest(b)


@pytest.mark.parametrize(
    "case",
    [
        "tokens-global-packed-partial",
        "tokens-blocks-padded-wrap",
        "tensor-fbzc-global-partial",
        "image-partial",
    ],
)
def test_the_digest_does_not_depend_on_threads_or_lookahead(data: Data, case: str) -> None:
    slow = forebay.Tuning(
        loader=forebay.tuning.Loader(threads=1, lookahead=1),
        stages=forebay.tuning.Stages(threads=1),
    )
    assert _record(make(data, case, slow))[0] == GOLDEN[case]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_failed_example_is_replaced_whole_and_counted(data: Data) -> None:
    _, got = _record(make(data, "tensor-raw-global-wrap-failures"), epochs=1)
    failures = 0
    for _, b in got:
        rows = np.asarray(b["row"])
        # Arrays of 4 and 5 rows are corrupt: each is replaced by another row of its batch.
        assert not (1 + rows % 5 > 3).any(), rows
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(np.asarray(b["fixed"])[i], _ramp(int(row)))
            np.testing.assert_array_equal(np.asarray(b["rag"])[i][: 1 + row % 5], _ragged(int(row)))
            assert int(np.asarray(b["rag_len"])[i]) == 1 + row % 5
        # (a replaced slot repeats its substitute's position)
        assert len(np.unique(b["position"])) == len(rows) - int(b["failures"])
        failures += int(b["failures"])
    # The wrapped tail uses some rows twice.
    assert failures >= sum(1 + i % 5 > 3 for i in range(TENSOR_ROWS))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "case",
    [
        "tokens-global-padded-partial",
        "tokens-blocks-packed-wrap",
        "tokens-global-packed-partial-rank1",
        "tensor-fbzc-global-partial",
        "tensor-raw-global-wrap-failures",
        "fields-partial",
    ],
)
def test_batches_match_their_declared_outputs(data: Data, case: str) -> None:
    from forebay._outputs import validate

    pipe = make(data, case)
    outputs = pipe._outputs()
    for _, b in _run(pipe):
        assert validate(outputs, b) == [], case
    if case.startswith("fields"):
        # (the nullable id declares its mask; the column without nulls declares none)
        assert outputs["id_"].null_mask == "id__is_null" and outputs["small"].null_mask is None
        broken = dict(b)
        broken["id_"] = np.where(b["id__is_null"], 7, b["id_"])
        if b["id__is_null"].any():
            assert validate(outputs, broken) == ["id_: a value other than -1 at a null"]


@gpu
@pytest.mark.parametrize("last", ["partial", "wrap"])
def test_the_gpu_image_path_delivers_the_cpu_paths_samples(data: Data, last: str) -> None:
    ds = data.get("image")
    cpu = _run(image_pipe(ds, last))
    dev = _run(image_pipe(ds, last, device="cuda:0"))
    assert len(cpu) == len(dev)
    for (sa, a), (sb, b) in zip(cpu, dev):
        assert sa == sb
        _same(a, b, ["row", "position", "epoch", "draw", "label"])
        assert a["image"].shape == b["image"].shape
        assert np.abs(a["image"].astype(np.int16) - b["image"].astype(np.int16)).mean() < 8


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as d:
        dd = Data(Path(d))
        for c in TOKEN_CASES + TENSOR_CASES + FIELD_CASES + IMAGE_CASES + EXTRA_CASES:
            print(f'    "{c}": "{_record(make(dd, c))[0]}",')
