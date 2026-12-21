"""Preference pairs (DPO, ORPO): forebay.index.tokenize(column=forebay.index.Preference(...))
tokenizes each pair once into one table row, the ids and completion masks TRL's DPOTrainer makes; a
pipeline delivers both sides of a pair in the same slot (never split across ranks), and a batch maps
to TRL's DataCollatorForPreference output exactly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay

WORDS = [
    "[PAD]",
    "[EOS]",
    "<user>",
    "<assistant>",
    "what",
    "is",
    "two",
    "plus",
    "three",
    "four",
    "five",
    "minus",
    "one",
    "six",
]
ID = {w: i for i, w in enumerate(WORDS)}
TEMPLATE = (
    "{% for m in messages %}{% if m['role'] == 'user' %}<user> {{ m['content'] }} "
    "{% else %}<assistant> {{ m['content'] }} [EOS] {% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)
TEXT = [
    ("what is two plus three", " five", " six"),
    ("what is five minus one", " four", " one three"),
    ("two plus four", " six", " five five five"),
    ("what is", " two", " one [EOS]"),
]


def _tokenizer() -> Any:
    """A transformers fast tokenizer over a word-level toy vocabulary (no download), as the docs'
    toy LM uses."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(ID, unk_token="[PAD]"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=t,
        eos_token="[EOS]",
        pad_token="[PAD]",
        additional_special_tokens=["<user>", "<assistant>"],
    )
    tok.chat_template = TEMPLATE
    return tok


def _records(conversational: bool) -> list[dict[str, Any]]:
    if not conversational:
        return [{"prompt": p, "chosen": c, "rejected": r} for p, c, r in TEXT]
    return [
        {
            "prompt": [{"role": "user", "content": p}],
            "chosen": [{"role": "assistant", "content": c.strip()}],
            "rejected": [{"role": "assistant", "content": r.strip()}],
        }
        for p, c, r in TEXT
    ]


def _dataset(tmp_path: Path, conversational: bool, repeat: int = 1) -> forebay.Dataset:
    src = tmp_path / "prefs.jsonl"
    with open(src, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in _records(conversational) * repeat)
    ix = forebay.index.tokenize(
        str(tmp_path / "prefs-tok"), str(src), _tokenizer(), column=forebay.index.Preference()
    )
    return ix.dataset


def _trl_rows(conversational: bool) -> list[dict[str, list[int]]]:
    """TRL's own tokenization of the records (DPOTrainer._prepare_dataset: EOS added to text
    responses, prompt and prompt + completion tokenized, the completion from their common
    prefix)."""
    data_utils = pytest.importorskip("trl.data_utils")
    tok = _tokenizer()
    out = []
    for r in _records(conversational):
        if conversational:
            p = data_utils._tokenize(tok, r["prompt"], add_generation_prompt=True)["input_ids"]
            pc = data_utils._tokenize(tok, r["prompt"] + r["chosen"])["input_ids"]
            pr = data_utils._tokenize(tok, r["prompt"] + r["rejected"])["input_ids"]
        else:
            c = r["chosen"] if r["chosen"].endswith(tok.eos_token) else r["chosen"] + tok.eos_token
            rj = (
                r["rejected"]
                if r["rejected"].endswith(tok.eos_token)
                else r["rejected"] + tok.eos_token
            )
            p = data_utils._tokenize(tok, r["prompt"])["input_ids"]
            pc = data_utils._tokenize(tok, r["prompt"] + c)["input_ids"]
            pr = data_utils._tokenize(tok, r["prompt"] + rj)["input_ids"]
        n = min(data_utils.common_prefix_length(p, pc), data_utils.common_prefix_length(p, pr))
        out.append({"prompt_ids": p[:n], "chosen_ids": pc[n:], "rejected_ids": pr[n:]})
    return out


def _sides(b: dict[str, Any]) -> list[dict[str, list[int]]]:
    """Each slot's pair in TRL's form: the prompt (the ids before the loss mask starts) and each
    completion."""
    out = []
    for i in range(len(b["row"])):
        pair: dict[str, list[int]] = {}
        for side in ("chosen", "rejected"):
            off = np.asarray(b[forebay.keys.offsets_of(f"{side}_ids")])
            ids = np.asarray(b[f"{side}_ids"])[off[i] : off[i + 1]].tolist()
            mask = np.asarray(b[f"{side}_loss_mask"])[off[i] : off[i + 1]].tolist()
            n = mask.index(1) if 1 in mask else len(mask)
            assert mask == [0] * n + [1] * (
                len(mask) - n
            )  # (the prompt is masked, the response counts)
            pair["prompt_ids"] = ids[:n]
            pair[f"{side}_ids"] = ids[n:]
        out.append(pair)
    return out


@pytest.mark.parametrize("conversational", [False, True], ids=["text", "chat"])
def test_pairs_are_tokenized_as_trl_tokenizes_them(tmp_path: Path, conversational: bool) -> None:
    ds = _dataset(tmp_path, conversational)
    plan = forebay.Plan(ds, global_batch_size=len(TEXT), seed=0, shuffle=forebay.Shuffle.NONE)
    ((_, b),) = list(
        forebay.Pipeline(plan, forebay.Fields(*forebay.index.Preference.COLUMNS))
        .to_numpy()
        .epoch(0)
    )
    assert b["chosen_ids"].dtype == np.int64 and b["chosen_loss_mask"].dtype == np.uint8
    assert _sides(b) == _trl_rows(conversational)


def test_a_batch_maps_to_trls_preference_collator(tmp_path: Path) -> None:
    """The docs' mapping of a batch to DPOTrainer's inputs gives what TRL's collator gives for the
    same pairs."""
    torch = pytest.importorskip("torch")
    dpo = pytest.importorskip("trl.trainer.dpo_trainer")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tokens_preference_map",
        Path(__file__).resolve().parents[2] / "docs" / "snippets" / "tokens_preference_map.py",
    )
    assert spec is not None and spec.loader is not None
    snippet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snippet)
    ds = _dataset(tmp_path, False, repeat=3)
    plan = forebay.Plan(ds, global_batch_size=4, seed=1)
    for _, b in (
        forebay.Pipeline(plan, forebay.Fields(*forebay.index.Preference.COLUMNS))
        .to_torch("cpu")
        .epoch(0)
    ):
        got = snippet.dpo_inputs(b, pad_id=0)
        ref = dpo.DataCollatorForPreference(pad_token_id=0)(
            _sides({k: np.asarray(v) if hasattr(v, "numpy") else v for k, v in b.items()})
        )
        for k in ("input_ids", "attention_mask", "completion_mask"):
            assert torch.equal(got[k], ref[k]), k


def test_a_pair_is_one_example_on_one_rank(tmp_path: Path) -> None:
    """Both sides of a pair come from one row: over two ranks each pair is delivered once, whole, in
    one slot."""
    ds = _dataset(tmp_path, False, repeat=5)
    plan = forebay.Plan(ds, global_batch_size=len(TEXT), seed=0, shuffle=forebay.Shuffle.NONE)
    _, b0 = next(
        iter(
            forebay.Pipeline(plan, forebay.Fields(*forebay.index.Preference.COLUMNS))
            .to_numpy()
            .epoch(0)
        )
    )
    first = _sides(b0)  # (rows 0..3: the four pairs, as stored)
    seen: list[int] = []
    for rank in range(2):
        plan = forebay.Plan(
            ds, global_batch_size=6, seed=2, world_size=2, rank=rank, last=forebay.Last.PARTIAL
        )
        pipe = forebay.Pipeline(plan, forebay.Fields(*forebay.index.Preference.COLUMNS)).to_numpy()
        for _, b in pipe.epoch(0):
            for i, pair in enumerate(_sides(b)):
                r = int(b["row"][i])
                assert pair == first[r % len(TEXT)], f"slot {i}: another pair than row {r}'s"
            seen += np.asarray(b["row"]).tolist()
    assert sorted(seen) == list(range(5 * len(TEXT)))


def test_preference_takes_no_prompt_or_eos(tmp_path: Path) -> None:
    src = tmp_path / "p.jsonl"
    src.write_text(json.dumps({"prompt": "what", "chosen": "two", "rejected": "one"}) + "\n")
    with pytest.raises(ValueError, match="no prompt= or eos="):
        forebay.index.tokenize(
            str(tmp_path / "t"), str(src), _tokenizer(), column=forebay.index.Preference(), eos=1
        )
