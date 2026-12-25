"""Conversations with images for Qwen2-VL-family models: forebay.ingest.tokenize and forebay.Image
against transformers' processor, its positions and a small model's loss. Skipped without
transformers, torch and the tokenizer (from the Hugging Face hub or its cache)."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "snippets"))
CHAT = forebay.ingest.Chat
#: Text and image entries as Qwen2.5-VL's own template renders them.
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% for c in m['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ c['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
#: Wide, tall, below the least pixels and above the most.
SIZES = {
    "wide.png": (640, 210),
    "tall.png": (123, 457),
    "tiny.png": (20, 31),
    "big.png": (900, 777),
}


@pytest.fixture(scope="module", params=[14, 16], ids=["qwen2.5", "qwen3"])
def processor(request: pytest.FixtureRequest) -> Any:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    transformers = pytest.importorskip("transformers")
    models = pytest.importorskip("transformers.models.qwen2_5_vl")
    try:
        tokenizer = transformers.Qwen2TokenizerFast.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except OSError as e:
        # No network and not in the cache.
        pytest.skip(str(e))
    # As from_pretrained(max_pixels=) makes it from the hub's settings.
    hub = {"min_pixels": 56 * 56, "max_pixels": 28 * 28 * 16384, "patch_size": request.param}
    kind = getattr(transformers, "Qwen2VLImageProcessorFast", transformers.Qwen2VLImageProcessor)
    images = kind.from_dict(hub, max_pixels=448 * 448)
    videos = transformers.Qwen2VLVideoProcessor()
    return models.Qwen2_5_VLProcessor(images, tokenizer, videos, chat_template=TEMPLATE)


def _turn(role: str, text: str, images: int = 0) -> dict[str, Any]:
    content = [{"type": "image"}] * images + [{"type": "text", "text": text}]
    return {"role": role, "content": content}


def _record(question: str, answer: str, *images: str) -> dict[str, Any]:
    messages = [_turn("user", question, len(images)), _turn("assistant", answer)]
    return {"messages": messages, "images": list(images)}


RECORDS = [
    _record("Hello!", "Hi there."),
    _record("What is this?", "A stripe.", "wide.png"),
    _record("Compare them.", "One is tall, the other tiny.", "tall.png", "tiny.png"),
    _record("And this?", "A big one.", "big.png"),
]


def _dataset(
    tmp_path: Path, processor: Any, records: list[dict[str, Any]], max_length: int | None = None
) -> forebay.Dataset:
    from PIL import Image

    rng = np.random.default_rng(0)
    for name, (w, h) in SIZES.items():
        # Blocks of noise: hard edges in both directions.
        a = rng.integers(0, 256, (h // 5 + 1, w // 5 + 1, 3), np.uint8)
        Image.fromarray(np.kron(a, np.ones((5, 5, 1), np.uint8))[:h, :w]).save(tmp_path / name)
    src = tmp_path / "chat.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    column = CHAT(images="images", max_length=max_length)
    forebay.ingest.tokenize(str(tmp_path / "ds"), str(src), processor, column=column)
    return forebay.Dataset(str(tmp_path / "ds"))


def _batch(ds: forebay.Dataset, n: int) -> Any:
    plan = forebay.Plan(ds, global_batch_size=n, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(
        plan,
        forebay.Image(CHAT.IMAGES, name="patches", select=forebay.Patches()),
        forebay.Fields(*CHAT.COLUMNS, "image_grid_thw", "position_ids"),
    )
    return next(iter(pipe.to_torch("cpu").epoch(0)))[1]


def _reference(processor: Any, tmp_path: Path, record: dict[str, Any]) -> Any:
    from PIL import Image

    text = processor.apply_chat_template(record["messages"])
    images = [Image.open(tmp_path / p) for p in record["images"]]
    return processor(text=[text], images=images or None, return_tensors="pt")


def _inputs(batch: Any, processor: Any) -> dict[str, Any]:
    from qwen_vl_map import qwen_vl_inputs

    ip = processor.image_processor
    return qwen_vl_inputs(batch, ip.image_mean, ip.image_std)


def _model(processor: Any) -> Any:
    """A Qwen2.5-VL of two small layers, with random weights."""
    import torch
    import transformers

    tok = processor.tokenizer
    patch = processor.image_processor.patch_size
    vision = dict(depth=2, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)
    vision |= dict(patch_size=patch, fullatt_block_indexes=[1], window_size=8 * patch)
    text = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2)
    text |= dict(num_attention_heads=2, num_key_value_heads=2)
    text["rope_scaling"] = {"type": "mrope", "mrope_section": [4, 6, 6]}
    ids = {
        f"{k}_token_id": tok.convert_tokens_to_ids(f"<|{t}|>")
        for k, t in (
            ("image", "image_pad"),
            ("video", "video_pad"),
            ("vision_start", "vision_start"),
            ("vision_end", "vision_end"),
        )
    }
    torch.manual_seed(0)
    config = transformers.Qwen2_5_VLConfig(vision_config=vision, text_config=text, **ids)
    return transformers.Qwen2_5_VLForConditionalGeneration(config).eval()


def test_ids_pixels_grids_and_positions_are_the_processors(tmp_path: Path, processor: Any) -> None:
    import torch

    batch = _batch(_dataset(tmp_path, processor, RECORDS), len(RECORDS))
    assert batch["row"].tolist() == list(range(len(RECORDS)))
    side = processor.image_processor.patch_size
    assert batch["patches"].shape[1:] == (3, side, side) and batch["patches"].dtype == torch.uint8
    refs = [_reference(processor, tmp_path, r) for r in RECORDS]
    got = _inputs(batch, processor)
    ids = torch.cat([r["input_ids"][0] for r in refs])
    assert torch.equal(got["input_ids"][0], ids)
    withs = [r for r in refs if "pixel_values" in r]
    assert torch.equal(got["image_grid_thw"], torch.cat([r["image_grid_thw"] for r in withs]))
    pixels = torch.cat([r["pixel_values"] for r in withs])
    # Equal to 1/50 of a level of 255: the same 8-bit pixels.
    assert got["pixel_values"].shape == pixels.shape
    assert float((got["pixel_values"] - pixels).abs().max()) < 0.02 / 255 / 0.28
    model = _model(processor).model
    # (transformers 4 finds the images by itself)
    kinds = "mm_token_type_ids" in inspect.signature(model.get_rope_index).parameters
    want = []
    for r in refs:
        kw = {"input_ids": r["input_ids"], "image_grid_thw": r.get("image_grid_thw")}
        if kinds:
            kw["mm_token_type_ids"] = (r["input_ids"] == model.config.image_token_id).int()
        want.append(model.get_rope_index(**kw)[0][:, 0])
    assert torch.equal(got["position_ids"][1:, 0], torch.cat(want, 1))
    # The batch's own columns: each image's first id, and its patches.
    starts = batch["image_starts"]
    of = batch[forebay.keys.offsets_of("image_starts")]
    rows = torch.repeat_interleave(torch.arange(len(RECORDS)), of[1:] - of[:-1])
    at = batch[forebay.keys.offsets_of("input_ids")][rows] + starts
    assert (ids[at] == model.config.image_token_id).all()
    assert (ids[at - 1] == model.config.vision_start_token_id).all()
    assert torch.equal(batch["image_patches"], got["image_grid_thw"].prod(1))


def test_the_packed_batchs_loss_is_the_conversations(tmp_path: Path, processor: Any) -> None:
    """One row of conversations end to end: the mean over its labels of each conversation's loss,
    computed alone from the processor's inputs."""
    import torch

    batch = _batch(_dataset(tmp_path, processor, RECORDS), len(RECORDS))
    got = _inputs(batch, processor)
    model = _model(processor)
    total = count = 0.0
    offsets = batch[forebay.keys.offsets_of("input_ids")].tolist()
    with torch.no_grad():
        # (a cache, which training has no use for, turns off how transformers tells packed
        # conversations apart)
        packed = float(model(**got, use_cache=False).loss)
        for r, a, b in zip(RECORDS, offsets, offsets[1:]):
            labels = got["labels"][:, a:b]
            ref = _reference(processor, tmp_path, r)
            n = int((labels != -100).sum())
            total += n * float(model(**ref, labels=labels).loss)
            count += n
    assert abs(packed - total / count) < 1e-4, (packed, total / count)


def test_a_cut_through_an_image_drops_it_and_its_markers(tmp_path: Path, processor: Any) -> None:
    record = RECORDS[2]
    ids = _reference(processor, _images(tmp_path, processor), record)["input_ids"][0].tolist()
    start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    second = ids.index(start, ids.index(start) + 1)
    last = ids.index(processor.tokenizer.convert_tokens_to_ids("<|vision_end|>"), second)
    # (from the id after its opening marker to the one before its closing marker is kept)
    for cut in (second + 1, second + 2, last):
        d = tmp_path / str(cut)
        d.mkdir()
        batch = _batch(_dataset(d, processor, [record], max_length=cut), 1)
        assert batch["input_ids"].tolist() == ids[:second], cut
        assert batch["image_index"].tolist() == [0]
        assert len(batch["patches"]) == int(batch["image_patches"].sum())
        assert len(batch["position_ids"]) == second


def _images(tmp_path: Path, processor: Any) -> Path:
    d = tmp_path / "whole"
    d.mkdir()
    _dataset(d, processor, RECORDS[2:3])
    return d


def test_whole_images_come_from_the_processors_size(tmp_path: Path, processor: Any) -> None:
    from PIL import Image

    ds = _dataset(tmp_path, processor, RECORDS[1:2])
    plan = forebay.Plan(ds, global_batch_size=1)
    pipe = forebay.Pipeline(plan, forebay.Image(CHAT.IMAGES)).transform(
        forebay.Resize((64, 96), interpolation=forebay.Interpolation.BICUBIC)
    )
    got = next(iter(pipe.to_numpy().epoch(0)))[1][CHAT.IMAGES][0].transpose(1, 2, 0)
    _, rows, cols = _reference(processor, tmp_path, RECORDS[1])["image_grid_thw"][0].tolist()
    side = processor.image_processor.patch_size
    im = Image.open(tmp_path / "wide.png").resize(
        (cols * side, rows * side), Image.Resampling.BICUBIC
    )
    want = np.asarray(im.resize((96, 64), Image.Resampling.BICUBIC)).astype(int)
    assert np.abs(got.astype(int) - want).max() <= 2


def _rows(pipe: Any) -> dict[int, dict[str, Any]]:
    """Each source row's patches and ids over an epoch."""
    keys = ("patches", "input_ids", "image_grid_thw", "position_ids")
    rows = forebay.source_rows(pipe)
    out: dict[int, dict[str, Any]] = {}
    for _, b in pipe.to_torch("cpu").epoch(0):
        ends = {k: b[forebay.keys.offsets_of(k)].tolist() for k in keys}
        for i, row in enumerate(b["row"].tolist()):
            out[int(rows[row])] = {k: b[k][ends[k][i] : ends[k][i + 1]].clone() for k in keys}
    return out


def test_primed_conversations_hold_their_images_at_the_processors_size(
    tmp_path: Path, processor: Any
) -> None:
    """A lossless copy delivers the same batch, and a JPEG copy the same but for the codec's
    loss."""
    import torch
    from PIL import Image

    from forebay.priming import plan_prime, prime_for

    ds = _dataset(tmp_path, processor, RECORDS)
    plan = forebay.Plan(ds, global_batch_size=2, seed=0)
    pipe = forebay.Pipeline(
        plan,
        forebay.Image(CHAT.IMAGES, name="patches", select=forebay.Patches()),
        forebay.Fields(*CHAT.COLUMNS, "image_grid_thw", "position_ids"),
    )
    want = _rows(pipe)
    assert sorted(want) == list(range(len(RECORDS)))
    # The PNGs stay lossless unless JPEG is asked for.
    specs, _, notes = plan_prime(pipe)
    assert specs[CHAT.IMAGES] == forebay.writer.Image(forebay.Codec.PNG, quality=95)
    assert any("lossless source" in n for n in notes)
    for name, codec in (("png", None), ("jpeg", forebay.Codec.JPEG)):
        report = prime_for(pipe, tmp_path / name, codec=codec, verify=len(RECORDS))
        assert report.verify is not None and report.verify[CHAT.IMAGES]["ok"]
        assert report.pipeline is not None
        got = _rows(report.pipeline)
        assert sorted(got) == sorted(want)
        for row, a in want.items():
            b = got[row]
            for k in ("input_ids", "image_grid_thw", "position_ids"):
                assert torch.equal(a[k], b[k])
            assert a["patches"].shape == b["patches"].shape
            if codec is None:
                assert torch.equal(a["patches"], b["patches"])
            elif len(a["patches"]):
                off = (a["patches"].int() - b["patches"].int()).abs().float().mean()
                assert float(off) < 6
    # Photos are lossy already: they become JPEG.
    with Image.open(tmp_path / "big.png") as im:
        im.save(tmp_path / "big.jpg", quality=95)
    photos = [RECORDS[0], _record("And this?", "A big one.", "big.jpg")]
    src = tmp_path / "photos.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in photos))
    forebay.ingest.tokenize(tmp_path / "photos", src, processor, column=CHAT(images="images"))
    lossy = replace(pipe, plan=replace(plan, dataset=forebay.Dataset(tmp_path / "photos")))
    specs, _, _ = plan_prime(lossy)
    assert specs[CHAT.IMAGES] == forebay.writer.Image(forebay.Codec.JPEG, quality=95)


def test_conversations_images_take_no_other_transcode(tmp_path: Path, processor: Any) -> None:
    ds = _dataset(tmp_path, processor, RECORDS)
    for spec in (
        forebay.writer.Image(forebay.Codec.FBZC),
        forebay.writer.Image(forebay.Codec.JPEG, short_side=64),
    ):
        with pytest.raises(ValueError, match="stored as JPEG or PNG"):
            forebay.prime(ds, tmp_path / "out", transcode={CHAT.IMAGES: spec})


def test_a_processor_with_another_rule_is_refused(tmp_path: Path, processor: Any) -> None:
    import copy

    other = copy.deepcopy(processor)
    other.image_processor.get_number_of_image_patches = lambda h, w, kw=None: 7
    with pytest.raises(ValueError, match="resize rule is not"):
        _dataset(tmp_path, other, RECORDS[1:2])
