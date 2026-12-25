"""Conversations with images: forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...)) and
its images against SmolVLM's processor, TRL's collator and the model's loss. Skipped
without transformers, trl, torch and the processor (from the Hugging Face hub or its cache)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
OVERVIEW = forebay.Resize((512, 512), interpolation=forebay.Interpolation.LANCZOS)
SIZES = {"cat.jpg": (640, 480), "dog.jpg": (300, 500), "sign.jpg": (512, 512)}
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "snippets"))


@pytest.fixture(scope="module")
def processor() -> Any:
    pytest.importorskip("torch")
    pytest.importorskip("trl")
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoProcessor.from_pretrained(MODEL)
    except OSError as e:
        # No network and not in the cache.
        pytest.skip(f"{MODEL}: {e}")


def _turn(role: str, text: str, images: int = 0) -> dict[str, Any]:
    return {
        "role": role,
        "content": [{"type": "image"}] * images + [{"type": "text", "text": text}],
    }


RECORDS = [
    {"messages": [_turn("user", "Hello!"), _turn("assistant", "Hi there.")], "images": []},
    {
        "messages": [_turn("user", "What is this?", 1), _turn("assistant", "A cat.")],
        "images": ["cat.jpg"],
    },
    {
        "messages": [_turn("user", "Compare them.", 2), _turn("assistant", "A dog, then a sign.")],
        "images": ["dog.jpg", "sign.jpg"],
    },
    {
        "messages": [_turn("user", "Describe it.", 1), _turn("assistant", "A sign. " * 80)],
        "images": ["sign.jpg"],
    },
]


def _data(tmp_path: Path, records: list[dict[str, Any]]) -> str:
    from PIL import Image

    rng = np.random.default_rng(0)
    for name, (w, h) in SIZES.items():
        y, x = np.mgrid[0:h, 0:w]
        rgb = np.stack([x * 255 // w, y * 255 // h, (x + y) % 256], -1) + rng.integers(
            0, 32, (h, w, 3)
        )
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(tmp_path / name, quality=90)
    src = tmp_path / "chat.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(src)


def _batch(ds: str, n: int) -> Any:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=n, seed=0)
    pipe = forebay.Pipeline(
        plan,
        forebay.Image(forebay.ingest.Chat.IMAGES, name="patches", select=forebay.Patches()),
        forebay.Image(forebay.ingest.Chat.IMAGES, name="overview"),
        forebay.Fields(*forebay.ingest.Chat.COLUMNS),
    ).transform(OVERVIEW, columns=["overview"])
    return next(iter(pipe.to_torch("cpu").epoch(0)))[1]


def _reference(
    processor: Any,
    tmp_path: Path,
    rows: list[int],
    records: list[dict[str, Any]],
    max_length: int | None = None,
) -> Any:
    from PIL import Image
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    examples = [
        {
            "messages": records[r]["messages"],
            "images": [Image.open(tmp_path / p) for p in records[r]["images"]],
        }
        for r in rows
    ]
    side = processor.tokenizer.truncation_side
    # forebay keeps a conversation's start; SmolVLM's cuts it.
    processor.tokenizer.truncation_side = "right"
    try:
        return DataCollatorForVisionLanguageModeling(processor, max_length=max_length)(examples)
    finally:
        processor.tokenizer.truncation_side = side


@pytest.mark.parametrize(
    ("chosen", "cut"), [((0, 1, 2), False), ((0, 1, 3), True)], ids=["whole", "truncated-turn"]
)
def test_ids_labels_and_pixels_match_the_processor(
    tmp_path: Path, processor: Any, chosen: tuple[int, ...], cut: bool
) -> None:
    """0, 1 and 2 images, and a long assistant turn after an image cut in its text 20 ids before its
    end: TRL's collator's batch (which refuses a cut through an image)."""
    import torch
    from PIL import Image
    from vlm_chat_map import vlm_inputs

    records = [RECORDS[i] for i in chosen]
    src = _data(tmp_path, records)
    max_length = None
    if cut:
        last = records[-1]
        full = processor(
            text=[processor.apply_chat_template(last["messages"])],
            images=[[Image.open(tmp_path / p) for p in last["images"]]],
            add_special_tokens=False,
        )
        max_length = len(full["input_ids"][0]) - 20
    forebay.ingest.tokenize(
        str(tmp_path / "ds"),
        src,
        processor,
        column=forebay.ingest.Chat(images="images", max_length=max_length),
    )
    batch = _batch(str(tmp_path / "ds"), len(records))
    rows = batch["row"].tolist()
    got = vlm_inputs(batch, pad_id=processor.tokenizer.pad_token_id)
    ref = _reference(processor, tmp_path, rows, records, max_length)
    # The long turn is cut, in its text: its image is kept.
    if max_length is not None:
        assert int(got["attention_mask"].sum(1).max()) == max_length
    for key in ("input_ids", "attention_mask", "labels", "pixel_attention_mask"):
        assert torch.equal(got[key], ref[key]), key
    # The same 8-bit pixels.
    d = (got["pixel_values"] - ref["pixel_values"]).abs() * 127.5
    assert float(d.max()) < 0.01, (float(d.mean()), float(d.max()))
    # Each image's first id is the processor's first token around it, and its patches add up.
    ids, starts = batch["input_ids"], batch["image_starts"]
    offs, img_offs = (
        batch[forebay.keys.offsets_of("input_ids")],
        batch[forebay.keys.offsets_of("image_starts")],
    )
    fake = processor.tokenizer.convert_tokens_to_ids("<fake_token_around_image>")
    for i in range(len(rows)):
        for s in starts[img_offs[i] : img_offs[i + 1]].tolist():
            assert int(ids[offs[i] + s]) == fake
    counts, p_offs = batch["image_patches"], batch[forebay.keys.offsets_of("patches")]
    for i in range(len(rows)):
        assert int(counts[img_offs[i] : img_offs[i + 1]].sum()) == int(p_offs[i + 1] - p_offs[i])
    assert torch.equal(batch[forebay.keys.offsets_of("overview")], img_offs)


def _conversations(tmp_path: Path, processor: Any) -> forebay.Plan:
    src = _data(tmp_path, RECORDS[:3])
    column = forebay.ingest.Chat(images="images")
    forebay.ingest.tokenize(str(tmp_path / "ds"), src, processor, column=column)
    ds = forebay.Dataset(str(tmp_path / "ds"))
    return forebay.Plan(ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE)


def _first(pipe: forebay.Pipeline) -> Any:
    return next(iter(pipe.to_torch("cpu").epoch(0)))[1]


def test_whole_images_of_several_sizes_and_filters_come_beside_the_patches(
    tmp_path: Path, processor: Any
) -> None:
    """Each source delivers what it delivers alone, and each filter resizes as PIL's does."""
    import torch
    from PIL import Image

    plan = _conversations(tmp_path, processor)
    images = forebay.ingest.Chat.IMAGES
    small = {
        "a": forebay.Resize((96, 128), interpolation=forebay.Interpolation.BICUBIC),
        "b": forebay.Resize((64, 64)),
    }
    pipe = forebay.Pipeline(
        plan,
        forebay.Image(images, name="a"),
        forebay.Image(images, name="p", select=forebay.Patches()),
        forebay.Image(images, name="b"),
    )
    for name, resize in small.items():
        pipe = pipe.transform(resize, columns=[name])
    together = _first(pipe)
    alone = _first(forebay.Pipeline(plan, forebay.Image(images, select=forebay.Patches())))
    assert torch.equal(together["p"], alone[images]) and len(alone[images])
    for name, resize in small.items():
        one = _first(forebay.Pipeline(plan, forebay.Image(images)).transform(resize))
        assert torch.equal(together[name], one[images])
        assert together[forebay.keys.offsets_of(name)].tolist() == [0, 0, 1, 3]
    # The last image, 512 x 512, is resized from the processor's size of it, 2048 x 2048.
    im = Image.open(tmp_path / "sign.jpg").convert("RGB")
    im = im.resize((2048, 2048), Image.Resampling.LANCZOS)
    for name, filt in (("a", Image.Resampling.BICUBIC), ("b", Image.Resampling.BILINEAR)):
        got = together[name][-1].permute(1, 2, 0).numpy().astype(int)
        want = np.asarray(im.resize((got.shape[1], got.shape[0]), filt)).astype(int)
        assert np.abs(got - want).max() <= 1, (name, np.abs(got - want).max())


def test_primed_conversations_give_the_same_patches_and_overview(
    tmp_path: Path, processor: Any
) -> None:
    """A photo above the processor's size is stored at it. One the processor enlarges is copied."""
    import torch
    from PIL import Image

    from forebay.priming import prime_for

    src = Path(_data(tmp_path, [RECORDS[1]]))
    with Image.open(tmp_path / "cat.jpg") as im:
        im.resize((2600, 2000)).save(tmp_path / "large.jpg", quality=90)
    (name,) = RECORDS[1]["images"]
    line = src.read_text()
    src.write_text(line + line.replace(name, "large.jpg"))
    images = forebay.ingest.Chat.IMAGES
    column = forebay.ingest.Chat(images="images")
    forebay.ingest.tokenize(tmp_path / "ds", src, processor, column=column)
    ds = forebay.Dataset(tmp_path / "ds")
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=2, shuffle=forebay.Shuffle.NONE),
        forebay.Image(images, name="patches", select=forebay.Patches()),
        forebay.Image(images, name="overview"),
    ).transform(OVERVIEW, columns=["overview"])
    want = _first(pipe)
    split = int(want[forebay.keys.offsets_of("patches")][1])
    for out, codec in (("png", forebay.Codec.PNG), ("jpeg", None)):
        report = prime_for(pipe, tmp_path / out, codec=codec)
        assert report.pipeline is not None
        got = _first(report.pipeline)
        for key, at in (("patches", split), ("overview", 1)):
            assert got[key].shape == want[key].shape
            assert torch.equal(got[key][:at], want[key][:at])
            off = (got[key][at:].int() - want[key][at:].int()).abs()
            if codec is None:
                assert 0 < int(off.max()) and float(off.float().mean()) < 2
            else:
                assert int(off.max()) == 0


def test_options_that_do_not_apply_to_conversations_images_are_refused(
    tmp_path: Path, processor: Any
) -> None:
    plan = _conversations(tmp_path, processor)
    images = forebay.ingest.Chat.IMAGES
    whole = forebay.Pipeline(plan, forebay.Image(images))
    patches = forebay.Image(images, name="p", select=forebay.Patches())
    with pytest.raises(ValueError, match="have sizes of their own"):
        next(iter(whole.to_torch("cpu").epoch(0)))
    with pytest.raises(ValueError, match="one forebay.Resize"):
        whole.transform(forebay.RandomResizedCrop(64))
    with pytest.raises(ValueError, match="one forebay.Resize"):
        forebay.Pipeline(plan, patches).transform(forebay.Resize((64, 64)))
    with pytest.raises(ValueError, match="sized twice"):
        whole.transform(forebay.Resize((64, 64))).transform(forebay.Resize((32, 32)))
    with pytest.raises(ValueError, match="same patches"):
        forebay.Pipeline(plan, patches, forebay.Image(images, name="q", select=forebay.Patches()))
    with pytest.raises(ValueError, match="does not apply"):
        forebay.Pipeline(plan, forebay.Image(images, jpeg=forebay.Jpeg.GPU))
    with pytest.raises(ValueError, match="alone"):
        forebay.Image(images, select=forebay.Patches((14, 14)))
    with pytest.raises(ValueError, match="give the patches' size"):
        forebay.Patches(per_row=2)


def test_loss_mask_counts_the_assistant_turn_only(tmp_path: Path, processor: Any) -> None:
    """The mask is 1 exactly on the ids the assistant message adds (its text and end of
    utterance)."""
    src = _data(tmp_path, RECORDS[1:2])
    forebay.ingest.tokenize(
        str(tmp_path / "ds"), src, processor, column=forebay.ingest.Chat(images="images")
    )
    batch = _batch(str(tmp_path / "ds"), 1)
    from PIL import Image

    msgs, img = RECORDS[1]["messages"], [Image.open(tmp_path / "cat.jpg")]

    def n(m: list[Any], gen: bool) -> int:
        text = processor.apply_chat_template(m, add_generation_prompt=gen)
        return len(processor(text=[text], images=[img], add_special_tokens=False)["input_ids"][0])

    # The newline after <end_of_utterance> does not count.
    begin, end = (
        n(msgs[:1], True),
        n(msgs, False) - 1,
    )
    mask = batch["loss_mask"].numpy()
    expect = np.zeros(len(mask), np.uint8)
    expect[begin:end] = 1
    assert np.array_equal(mask, expect)


def test_a_cut_through_an_image_drops_the_image(tmp_path: Path, processor: Any) -> None:
    """With max_length inside the second image's ids, the conversation ends before that image, which
    is gone with its pixels; the first image survives whole."""
    from PIL import Image

    src = _data(tmp_path, RECORDS[2:3])
    full = processor(
        text=[processor.apply_chat_template(RECORDS[2]["messages"])],
        images=[[Image.open(tmp_path / p) for p in RECORDS[2]["images"]]],
        add_special_tokens=False,
    )
    ids = list(full["input_ids"][0])
    fake = processor.tokenizer.convert_tokens_to_ids("<fake_token_around_image>")
    # (two images in a row: the first's closing token, then the second's opening one)
    second = next(i + 1 for i in range(len(ids) - 1) if ids[i] == ids[i + 1] == fake)
    forebay.ingest.tokenize(
        str(tmp_path / "ds"),
        src,
        processor,
        column=forebay.ingest.Chat(images="images", max_length=second + 10),
    )
    batch = _batch(str(tmp_path / "ds"), 1)
    assert batch["input_ids"].tolist() == ids[:second]
    assert batch["image_index"].tolist() == [0]
    ref = np.asarray(full["pixel_values"][0][: int(batch["image_patches"][0]) + 1])
    frames = np.concatenate([batch["patches"].numpy(), batch["overview"].numpy()])
    got = (frames.astype(np.float32) / 255 - 0.5) / 0.5
    assert got.shape == ref.shape and float(np.abs(got - ref).max()) * 127.5 < 0.01


@pytest.mark.filterwarnings("ignore:forebay. 1 sample")
def test_a_corrupt_image_replaces_the_whole_conversation(tmp_path: Path, processor: Any) -> None:
    """A failed image fails its example: the slot holds another conversation of the batch, ids and
    pixels alike."""
    src = _data(tmp_path, RECORDS[:3])
    forebay.ingest.tokenize(
        str(tmp_path / "ds"), src, processor, column=forebay.ingest.Chat(images="images")
    )
    clean = _batch(str(tmp_path / "ds"), 3)
    (blob,) = (tmp_path / "ds" / "data").glob("images-*.bin")
    raw = bytearray(blob.read_bytes())
    # The first JPEG of the second container on.
    at = raw.index(b"\xff\xd8\xff", raw.index(b"FBTL", 4))
    raw[at : at + 600] = bytes(600)
    blob.write_bytes(bytes(raw))
    batch = _batch(str(tmp_path / "ds"), 3)
    assert batch["failures"] == 1
    rows = batch["row"].tolist()
    assert len(set(rows)) == 2
    by_row = {int(r): i for i, r in enumerate(clean["row"].tolist())}
    for key in ("input_ids", "patches", "overview"):
        o, co = batch[forebay.keys.offsets_of(key)], clean[forebay.keys.offsets_of(key)]
        for i, r in enumerate(rows):
            j = by_row[r]
            assert np.array_equal(
                batch[key][o[i] : o[i + 1]].numpy(), clean[key][co[j] : co[j + 1]].numpy()
            )


def test_the_model_loss_matches_trl_collator(tmp_path: Path, processor: Any) -> None:
    """SmolVLM's loss on forebay's batch is the loss on TRL's collator's batch of the same
    conversations."""
    import torch
    import transformers
    from vlm_chat_map import vlm_inputs

    # The suite's workers share one GPU: the model's activations would crowd them out.
    device = "cpu"
    try:
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            MODEL, torch_dtype=torch.float32
        )
    except OSError as e:
        pytest.skip(f"{MODEL}: {e}")
    model = model.to(device).eval()
    src = _data(tmp_path, RECORDS[:2])
    forebay.ingest.tokenize(
        str(tmp_path / "ds"), src, processor, column=forebay.ingest.Chat(images="images")
    )
    batch = _batch(str(tmp_path / "ds"), 2)
    got = vlm_inputs(batch, pad_id=processor.tokenizer.pad_token_id)
    ref = _reference(processor, tmp_path, batch["row"].tolist(), RECORDS)
    with torch.no_grad():
        losses = [
            float(model(**{k: v.to(device) for k, v in b.items()}).loss) for b in (got, dict(ref))
        ]
    assert abs(losses[0] - losses[1]) < 1e-2 * max(1.0, abs(losses[1])), losses
