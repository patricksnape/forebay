"""Chat and SFT data preparation: forebay.ingest.tokenize(column=forebay.ingest.Chat(...)), rendered
token ids and assistant masks through forebay.ingest.from_loader, and the check that counts the
documents packing cuts past their answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer

WORDS = ["[UNK]", "[EOS]", "<user>", "<assistant>", "<system>", "x", "y", "a", "b", "c"]
ID = {w: i for i, w in enumerate(WORDS)}

#: A chat template whose assistant output, end-of-turn token included, is a generation block.
GENERATION = (
    "{% for m in messages %}{% if m['role'] == 'user' %}<user> {{ m['content'] }} "
    "{% elif m['role'] == 'system' %}<system> {{ m['content'] }} "
    "{% else %}<assistant> {% generation %}{{ m['content'] }} [EOS]{% endgeneration %} {% endif %}"
    "{% endfor %}{% if add_generation_prompt %}<assistant> {% endif %}"
)
#: The same template without the markers: masked by rendering prefixes.
PLAIN = GENERATION.replace("{% generation %}", "").replace("{% endgeneration %}", "")

TWO_TURNS = [
    {"role": "user", "content": "x"},
    {"role": "assistant", "content": "a"},
    {"role": "user", "content": "y"},
    {"role": "assistant", "content": "b"},
]


def _tokenizer() -> Any:
    """A transformers fast tokenizer over a word-level toy vocabulary (no download)."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(ID, unk_token="[UNK]"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=t,
        eos_token="[EOS]",
        additional_special_tokens=["<user>", "<assistant>", "<system>"],
    )


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return str(path)


def _stored(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """The ids and loss mask of the shards under `directory`, in order."""
    bins = sorted(directory.glob("data/tokens-*/*.bin"))
    ids = np.concatenate([np.fromfile(b, np.uint16) for b in bins])
    mask = np.concatenate([np.fromfile(b.with_suffix(".loss"), np.uint8) for b in bins])
    return ids, mask


@pytest.mark.parametrize("template", [GENERATION, PLAIN], ids=["generation", "prefixes"])
def test_chat_counts_the_assistant_turns_and_their_end_of_turn(
    tmp_path: Path, template: str
) -> None:
    """TRL's assistant-only loss: in a two-turn conversation exactly `a, EOS, b, EOS` count."""
    tok = _tokenizer()
    src = _jsonl(tmp_path / "chat.jsonl", [{"messages": TWO_TURNS}])
    forebay.ingest.tokenize(
        str(tmp_path / "tok"), src, tok, column=forebay.ingest.Chat(template=template)
    )
    ids, mask = _stored(tmp_path / "tok")
    assert [WORDS[i] for i in ids[mask == 1]] == ["a", "[EOS]", "b", "[EOS]"]
    # (transformers' own assistant mask of the marked template, which TRL trains on)
    ref = tok.apply_chat_template(
        TWO_TURNS, chat_template=GENERATION, return_dict=True, return_assistant_tokens_mask=True
    )
    np.testing.assert_array_equal(ids, ref["input_ids"])
    np.testing.assert_array_equal(mask, ref["assistant_masks"])


def test_chat_conversations_deliver_only_assistant_targets(tmp_path: Path) -> None:
    tok = _tokenizer()
    convs = [[{"role": "system", "content": "c"}, *TWO_TURNS], TWO_TURNS[:2]] * 50
    src = _jsonl(tmp_path / "chat.jsonl", [{"messages": c, "other": 1} for c in convs])
    ix = forebay.ingest.tokenize(
        str(tmp_path / "tok"), src, tok, column=forebay.ingest.Chat(template=PLAIN)
    )
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=4,
        seed=0,
        units=forebay.TokenWindows(32, packing=forebay.DocumentPacking(pad_id=0)),
    )
    pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()
    for step, b in pipe.epoch(0):
        t, lm = np.asarray(b["tokens"]), np.asarray(b["loss_mask"])
        counted = t[:, 1:][lm == 1]
        assert set(counted.tolist()) <= {ID["a"], ID["b"], ID["[EOS]"]}
        assert (lm == 1).sum() == 2 * (t[:, 1:] == ID["a"]).sum() + 2 * (t[:, 1:] == ID["b"]).sum()
        if step == 5:
            break


def test_chat_template_that_rewrites_earlier_turns_needs_markers(tmp_path: Path) -> None:
    """A template that renders an earlier assistant turn unlike the last one cannot be masked by
    prefixes."""
    tok = _tokenizer()
    last_only = PLAIN.replace(
        "{{ m['content'] }} [EOS]", "{{ m['content'] if loop.last else 'c' }} [EOS]"
    )
    src = _jsonl(tmp_path / "chat.jsonl", [{"messages": TWO_TURNS}])
    with pytest.raises(ValueError, match="generation"):
        forebay.ingest.tokenize(
            str(tmp_path / "tok"), src, tok, column=forebay.ingest.Chat(template=last_only)
        )


def test_chat_refuses_what_is_not_a_conversation(tmp_path: Path) -> None:
    tok = _tokenizer()
    chat = forebay.ingest.Chat(template=PLAIN)
    src = _jsonl(tmp_path / "text.jsonl", [{"messages": "x a"}])
    with pytest.raises(ValueError, match="not chat messages"):
        forebay.ingest.tokenize(str(tmp_path / "t1"), src, tok, column=chat)
    good = _jsonl(tmp_path / "chat.jsonl", [{"messages": TWO_TURNS}])
    with pytest.raises(ValueError, match="no prompt= or eos="):
        forebay.ingest.tokenize(str(tmp_path / "t2"), good, tok, column=chat, eos=1)
    with pytest.raises(ValueError, match="no chat template"):
        forebay.ingest.tokenize(str(tmp_path / "t3"), good, tok, column=forebay.ingest.Chat())


def test_rendered_ids_and_assistant_masks_from_a_dataset(tmp_path: Path) -> None:
    """Already-rendered `input_ids` and `assistant_masks` (a TRL-processed split) are written by
    from_loader."""
    rows = [
        {
            "input_ids": [2, 5, 3, 7, 1, 2, 6, 3, 8, 1],
            "assistant_masks": [0, 0, 0, 1, 1, 0, 0, 0, 1, 1],
        }
    ] * 20
    schema = {"input_ids": writer.Tokens(), "assistant_masks": writer.LossMask()}
    ix = forebay.ingest.from_loader(str(tmp_path / "tok"), rows, schema)
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=2,
        seed=0,
        units=forebay.TokenWindows(16, packing=forebay.DocumentPacking(pad_id=0)),
    )
    pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()
    _, b = next(pipe.steps())
    t, lm = np.asarray(b["tokens"]), np.asarray(b["loss_mask"])
    # One document of 10 ids per sample of 17.
    assert sorted(t[:, 1:][lm == 1].tolist()) == sorted([7, 1, 8, 1] * len(t))


def _words() -> object:
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"[UNK]": 0, "[EOS]": 1, **{f"w{k}": k + 2 for k in range(100)}}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return t


def test_check_counts_documents_that_packing_cuts_past_their_answer(tmp_path: Path) -> None:
    """A prompt longer than a sample leaves its answer past the cut: no target it keeps counts."""
    short = {"q": "w1 w2", "a": "w3 w4"}
    long_prompt = {"q": " ".join(["w5"] * 40), "a": "w6 w7"}
    long_answer = {"q": "w8", "a": " ".join(["w9"] * 40)}
    src = _jsonl(tmp_path / "sft.jsonl", [short] * 30 + [long_prompt] * 2 + [long_answer])
    ix = forebay.ingest.tokenize(
        str(tmp_path / "tok"), src, _words(), column="a", prompt="q", eos=1
    )
    pack = forebay.DocumentPacking(pad_id=0)
    plan = forebay.Plan(
        ix.dataset, global_batch_size=4, seed=0, units=forebay.TokenWindows(16, packing=pack)
    )
    pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()
    rep = pipe.check(raise_on=None)
    issue = next(i for i in rep if i.title == "packing cuts away every supervised target")
    assert issue.severity is forebay.options.Severity.WARNING
    # (as docs/guides/language-models.md prints it)
    assert str(issue) == (
        "[warning] packing cuts away every supervised target: 2 of 33 documents are longer than a "
        "sample (17 ids) and no target they keep counts in the loss (3 documents are cut in "
        "all)\n    fix: a larger seq_len, or shorter prompts when preparing the data (cut the "
        "prompt, keep the answer), or leave these documents out"
    )
    # (what training gets: the long prompts' samples count no target)
    for step, b in pipe.epoch(0):
        t, lm = np.asarray(b["tokens"]), np.asarray(b["loss_mask"])
        for row, m in zip(t, lm):
            # A long prompt's sample: w5 is id 7.
            if row[0] == 7:
                assert not m.any()
    # Long enough for every document: nothing is cut.
    whole = forebay.Pipeline(
        forebay.Plan(
            ix.dataset, global_batch_size=4, seed=0, units=forebay.TokenWindows(64, packing=pack)
        ),
        forebay.Tokens(loss_mask=True),
    ).to_numpy()
    assert not [i for i in whole.check(raise_on=None) if "cut" in i.title]
    # Without a loss mask every target counts: the cut is information only.
    nomask = forebay.Pipeline(plan, forebay.Tokens()).to_numpy()
    assert not [i for i in nomask.check(raise_on=None) if "cut" in i.title]


def test_the_size_of_an_image_processor_is_a_mapping_or_a_size_dict() -> None:
    """transformers gives an image processor's sizes as dicts or as its own `SizeDict`."""
    from types import SimpleNamespace

    from forebay.ingest._vision import _Rule

    image_utils = pytest.importorskip("transformers.image_utils")
    size_dict = getattr(image_utils, "SizeDict", dict)
    for kind in (dict, size_dict):
        ip = SimpleNamespace(
            size=kind(longest_edge=1456),
            max_image_size=kind(longest_edge=364),
            do_image_splitting=True,
            resample=1,
        )
        rule = _Rule(ip)
        assert (rule.longest, rule.tile) == (1456, 364)
        ip.size = kind(height=224, width=224)
        with pytest.raises(ValueError, match="is not one forebay delivers pixels for"):
            _Rule(ip)
