"""Text with every batch: a string column (captions, prompts, transcripts) delivered as a list per
batch, deterministic per-use text ops, and an optional tokenizer.

    pipe = (fb.Pipeline(plan).image(size=224)
            .text("txt", fb.Choice("\\n"), fb.TagShuffle(keep=1), fb.CaptionDropout(0.05),
                  tokenizer=open_clip.get_tokenizer("ViT-B-32")))
    for step, b in pipe:  # b["txt"]: list[str]; b["txt_tokens"]: the tokenizer's output

Ops run in order, each use drawing from (plan seed, the sample's stream position, op), like
forebay.geometric / forebay.augment: the same captions for any rank layout, thread count or
resume. kohya sd-scripts semantics for the tag ops (shuffle_caption, keep_tokens,
caption_tag_dropout_rate, caption_dropout_rate).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Choice:
    """One of the caption's `sep`-separated alternatives, uniformly (several captions per image)."""
    sep: str = "\n"


@dataclass(frozen=True)
class TagShuffle:
    """Shuffle the `sep`-separated tags, keeping the first `keep` in place (kohya
    shuffle_caption + keep_tokens)."""
    sep: str = ","
    keep: int = 0


@dataclass(frozen=True)
class TagDropout:
    """Drop each tag with probability `p`, never the first `keep` (kohya caption_tag_dropout_rate)."""
    p: float = 0.1
    sep: str = ","
    keep: int = 0


@dataclass(frozen=True)
class CaptionDropout:
    """Replace the whole caption by `replacement` with probability `p` (kohya caption_dropout_rate;
    classifier-free guidance training)."""
    p: float = 0.1
    replacement: str = ""


_OPS = (Choice, TagShuffle, TagDropout, CaptionDropout)


def _split(s: str, sep: str) -> list:
    return [t.strip() for t in s.split(sep)] if s else []


def _rng(seed: int, position: int, op: int) -> np.random.Generator:
    return np.random.default_rng([seed & 0xFFFFFFFF, seed >> 32, int(position), op])


def apply(text: str, ops, seed: int, position: int) -> str:
    """`ops` applied to one use's text (draws keyed by seed, position and op index)."""
    for i, o in enumerate(ops):
        g = _rng(seed, position, 64 + i)
        if isinstance(o, Choice):
            alts = [a for a in text.split(o.sep) if a.strip()] or [text]
            text = alts[int(g.integers(len(alts)))].strip()
        elif isinstance(o, TagShuffle):
            t = _split(text, o.sep)
            head, tail = t[: o.keep], t[o.keep:]
            tail = [tail[j] for j in g.permutation(len(tail))]
            text = (o.sep + " ").join(head + tail)
        elif isinstance(o, TagDropout):
            t = _split(text, o.sep)
            keep = [x for j, x in enumerate(t) if j < o.keep or g.random() >= o.p]
            text = (o.sep + " ").join(keep)
        elif isinstance(o, CaptionDropout):
            if g.random() < o.p:
                text = o.replacement
        else:
            raise TypeError(f"text: unknown op {o!r}")
    return text


def column_strings(ds, column: str) -> list:
    """The dataset's string column `column` per row (manifest scalars or the Lance table)."""
    from forebay.annotations import _is_lance, _lance, _manifest_scalars

    if _is_lance(ds):
        t = _lance(ds).to_table(columns=[column])
    else:
        t = _manifest_scalars(ds)
        if column not in t.column_names:
            raise ValueError(f"text: no column {column!r} (have {t.column_names})")
        t = t.select([column])
    return ["" if v is None else str(v) for v in t.column(0).to_pylist()]


class Text:
    """A pipeline map stage (Pipeline.text): batch[column] = the rows' texts after `ops`; with a
    tokenizer, batch[out] = tokenizer(texts)."""

    def __init__(self, column, ops, seed, source, tokenizer=None, out=None):
        for o in ops:
            if not isinstance(o, _OPS):
                raise TypeError(f"text: unknown op {o!r}")
        self.column, self.ops, self.seed, self.source = column, tuple(ops), seed, source
        self.tokenizer, self.out = tokenizer, out or f"{column}_tokens"
        self._strings = None

    def __call__(self, batch):
        if self._strings is None:
            self._strings = column_strings(self.source, self.column)
        rows = [int(r) for r in np.asarray(batch["row"]).reshape(-1)]
        pos = np.asarray(batch["position"], np.int64).reshape(-1)
        texts = [apply(self._strings[r], self.ops, self.seed, int(p)) for r, p in zip(rows, pos)]
        out = dict(batch)
        out[self.column] = texts
        if self.tokenizer is not None:
            out[self.out] = self.tokenizer(texts)
        return out
