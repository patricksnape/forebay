"""Tokenize a text corpus into Megatron shards and index them: `forebay.ingest.tokenize`.

The documents of JSONL (`.jsonl`, `.jsonl.gz`), Parquet or text files (`.txt`: one document per
file) are encoded in parallel in Rust with any Hugging Face tokenizer, in file order, and written as
Megatron `.bin` / `.idx` shards (uint16 ids when the vocabulary fits, int32 otherwise). With
`prompt=`, each document is a prompt and its response, and a loss mask beside each shard (`.loss`,
one byte per id) counts only the response's ids. With `column=forebay.ingest.Chat(...)`, each
document is a conversation rendered through the tokenizer's chat template, and the loss mask counts
only the assistant turns' ids. The result is indexed with `forebay.index.tokens`, ready for
`Tokens`. With `column=forebay.ingest.Preference(...)`, each record is a preference pair (a prompt,
a chosen and a rejected response, for DPO or ORPO), written as one row of a table: each side's ids
and loss mask, read with `Fields`.

```python
import forebay

indexed = forebay.ingest.tokenize(
    "data/web-tok", "data/web/*.jsonl.gz", "gpt2", eos=50256
)
```
"""

from __future__ import annotations

import glob
import gzip
import importlib
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, IO, Any, ClassVar

import numpy as np

from forebay._paths import location, path_str
from forebay.text import local_path
from forebay._inputs import check_names, json_rows, reading
from forebay._output import Output, check_output
from forebay._indexed import Indexed, no_match, resolver

if TYPE_CHECKING:
    from forebay._forebay import TokenShardWriter

#: Documents per batch handed to the tokenizer.
BATCH = 4096


@dataclass(frozen=True)
class Chat:
    """`forebay.ingest.tokenize(column=)` spec: conversations, rendered through a chat template.

    Each record's `column` is a list of messages, `{"role": ..., "content": ...}` dicts (the Hugging
    Face and TRL convention). A conversation is rendered by the tokenizer's chat template
    (transformers' `apply_chat_template`) and tokenized as one document, and its loss mask counts
    the assistant turns' ids only, as TRL's `assistant_only_loss` does:

    - A template that marks the assistant's output with `{% generation %}` ... `{% endgeneration %}`
      masks with transformers' `return_assistant_tokens_mask`: the ids rendered inside those blocks
      count.
    - A template without those markers masks by rendering prefixes: for each assistant message, the
      ids of the text the template adds for it count, from the end of the generation prompt to the
      start of the next message. That is the message's content and its end-of-turn tokens;
      whitespace after a special token that ends the turn (ChatML's newline after `<|im_end|>`) does
      not count. Each prefix of the conversation must render as a prefix of the whole: a template
      that renders earlier turns differently (one that drops their reasoning, for example) raises,
      and needs the markers.

    Rendering needs `transformers`. The tokenizer is a transformers fast tokenizer, a hub id or
    directory it loads, or a `tokenizers.Tokenizer` (with `template=`).

    With `images=`, each record also holds a list of images, one per image placeholder of its
    messages (content entries `{"type": "image"}`, as the Hugging Face processors take), and the
    tokenizer is the vision-language model's processor (a transformers `AutoProcessor`, or its hub
    id or directory). Each placeholder becomes the ids the processor gives an image of that size,
    never supervised. The dataset written holds one row per conversation, so a conversation and its
    images are one example: its list columns `COLUMNS` (read with `Fields`) and its images in the
    blob column `IMAGES`, which `forebay.Image(forebay.ingest.Chat.IMAGES)` reads as the
    processor's pixels. The processor is an Idefics3's (SmolVLM, Idefics3) or a Qwen2-VL's
    (Qwen2-VL, Qwen2.5-VL, Qwen3-VL). A Qwen's dataset has two more list columns, `image_grid_thw`
    (per image, its frames, rows and columns of patches) and `position_ids` (per id, its time,
    height and width).

    Args:
        column: The field holding each record's messages.
        template: A Jinja chat template to render with. `None` uses the tokenizer's own.
        images: The field holding each record's images: paths (relative to the record's file), bytes
            or `{"bytes": ..., "path": ...}` dicts. `None` means text conversations, written as
            token shards for `Tokens`.
        max_length: With `images`, the most ids a conversation keeps: it is cut there, or at the
            start of an image the cut would split, which is dropped with its pixels. `None` keeps
            whole conversations.
    """

    column: str = "messages"
    _: KW_ONLY
    template: str | None = None
    images: str | None = None
    max_length: int | None = None
    #: With `images`: the list columns of the dataset written. `input_ids` (int64) and `loss_mask`
    #: (uint8, 1 on the assistant turns' ids); per kept image, `image_starts` (its first id's
    #: position in `input_ids`), `image_patches` (its patches among the batch's) and
    #: `image_index` (its place in the record's images).
    COLUMNS: ClassVar[tuple[str, str, str, str, str]] = (
        "input_ids",
        "loss_mask",
        "image_starts",
        "image_patches",
        "image_index",
    )
    #: With `images`: the blob column of each conversation's images, for `forebay.Image`.
    IMAGES: ClassVar[str] = "images"


@dataclass(frozen=True)
class Preference:
    """`forebay.ingest.tokenize(column=)` spec: preference pairs.

    A pair is a prompt with a chosen and a rejected response.

    Each record is one pair, and the dataset written holds one row per pair, so a pair is one
    example: both sides are in the same slot of the same step, on one rank. The row's list columns
    `COLUMNS` hold each side's ids, the prompt followed by the response, and its loss mask, 1 on the
    response's ids and 0 on the prompt's. Read them with
    `forebay.Pipeline(plan, forebay.Fields(*forebay.ingest.Preference.COLUMNS))`: each arrives end
    to end, beside its offsets (`B + 1`, the side's `cu_seqlens`) and lengths.

    The ids are those TRL's `DPOTrainer` makes. Text records: the response ends with the tokenizer's
    end-of-sequence token (added when it does not), the prompt and the prompt with each response are
    tokenized as the tokenizer does by default, and the response starts where the tokenized prompt
    stops being a prefix of both. Conversational records (lists of `{"role": ..., "content": ...}`
    messages for the prompt and each response) are rendered with the tokenizer's chat template, the
    prompt with its generation prompt.

    The tokenizer is a transformers tokenizer, a hub id or directory it loads, or a
    `tokenizers.Tokenizer` (then the end-of-sequence token is the tokenizer's `eos_token` if it has
    one). Tokenizing needs `transformers`.

    Args:
        prompt: The field holding each record's prompt.
        chosen: The field holding the chosen response.
        rejected: The field holding the rejected response.
        eos_token: The end-of-sequence token text that ends each text response. `None` uses the
            tokenizer's.
    """

    prompt: str = "prompt"
    _: KW_ONLY
    chosen: str = "chosen"
    rejected: str = "rejected"
    eos_token: str | None = None
    #: The list columns of the dataset written: each side's ids (int64) and loss mask (uint8).
    COLUMNS: ClassVar[tuple[str, str, str, str]] = (
        "chosen_ids",
        "chosen_loss_mask",
        "rejected_ids",
        "rejected_loss_mask",
    )


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _preference_ids(
    tok: Any, eos: str | None, prompt: Any, chosen: Any, rejected: Any
) -> tuple[list[int], list[int], int]:
    """A pair's (prompt + chosen ids, prompt + rejected ids, prompt ids that both share)."""
    if isinstance(prompt, list):

        def ids(messages: list[Any], gen: bool = False) -> list[int]:
            r = tok.apply_chat_template(
                messages, tokenize=True, return_dict=True, add_generation_prompt=gen
            )
            return list(r["input_ids"])

        p, pc, pr = ids(prompt, True), ids(prompt + chosen), ids(prompt + rejected)
    else:
        if eos:
            chosen = chosen if chosen.endswith(eos) else chosen + eos
            rejected = rejected if rejected.endswith(eos) else rejected + eos
        p, pc, pr = (
            list(tok(text=t)["input_ids"]) for t in (prompt, prompt + chosen, prompt + rejected)
        )
    return pc, pr, min(_common_prefix(p, pc), _common_prefix(p, pr))


def _tokenize_preference(
    out: Output, paths: Sequence[str], tokenizer: object, pref: Preference
) -> Indexed:
    """Write the preference pairs of `paths` as a table of each side's ids and loss mask.

    The table is indexed."""
    from forebay.index._files import index_table

    tok = _chat_tokenizer(tokenizer)
    eos = pref.eos_token if pref.eos_token is not None else getattr(tok, "eos_token", None)
    cols: dict[str, list[Any]] = {c: [] for c in Preference.COLUMNS}
    fields = [pref.prompt, pref.chosen, pref.rejected]
    for path in paths:
        if path.endswith((".txt", ".txt.gz", ".md")):
            raise ValueError(f"{path}: a text file holds no preference pairs")
        for p, c, r in _rows(path, fields):
            conv = isinstance(p, list)
            for name, v in zip(fields, (p, c, r)):
                if conv:
                    _messages(path, name, v)
                else:
                    _text(path, name, v)
            pc, pr, n = _preference_ids(tok, eos, p, c, r)
            for side, ids in (("chosen", pc), ("rejected", pr)):
                cols[f"{side}_ids"].append(np.asarray(ids, np.int64))
                mask = np.ones(len(ids), np.uint8)
                mask[:n] = 0
                cols[f"{side}_loss_mask"].append(mask)
    if not cols["chosen_ids"]:
        raise ValueError("forebay.ingest.tokenize: no preference pairs")
    return out.publish(lambda: index_table(out.root, cols, overwrite=True))


#: A chat template that marks the assistant's output (`{% generation %}`).
_GENERATION = re.compile(r"\{%-?\s*generation\s*-?%\}")


def _open_text(path: str) -> IO[str]:
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def _text(path: str, column: str, v: Any) -> str:
    """A record's `column` value, which must be text.

    A structured value (chat messages, a dict) or a number has no single rendering, and `str()` of
    it would tokenize its Python representation."""
    if isinstance(v, str):
        return v
    raise ValueError(
        f"{path}: column {column!r} holds {type(v).__name__}, not text: render structured records "
        "(chat messages through the tokenizer's chat template, for example) to text first"
    )


def _rows(path: str, columns: Sequence[str]) -> Iterator[list[Any]]:
    """Each record of a JSONL or Parquet file as its `columns`' values.

    Raises:
        ValueError: The file cannot be read, or lacks a column."""
    where = "forebay.ingest.tokenize"
    if path.endswith((".jsonl", ".jsonl.gz", ".json.gz", ".ndjson")):
        with _open_text(path) as f:
            for i, row in json_rows(_lines(f, path), path):
                if any(c not in row for c in columns):
                    check_names(where, columns, row, f"{path}, line {i}")
                yield [row[c] for c in columns]
    elif path.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ImportError(f"{where}: reading Parquet needs pyarrow: pip install pyarrow") from e
        with reading(path, "Parquet"):
            table = pq.ParquetFile(path)
        check_names(where, columns, table.schema_arrow.names, path)
        for batch in table.iter_batches(columns=list(columns), batch_size=BATCH):
            cols = [batch.column(c).to_pylist() for c in columns]
            yield from (list(vals) for vals in zip(*cols))
    else:
        raise ValueError(f"{path}: {where} reads .jsonl(.gz), .parquet and .txt files")


def _lines(f: IO[str], path: str) -> Iterator[str]:
    """The lines of `f`, the open file at `path`."""
    with reading(path, "text"):
        yield from f


def _records(path: str, columns: Sequence[str]) -> Iterator[list[str]]:
    """Each document of `path` as its `columns`' strings."""
    if path.endswith((".txt", ".txt.gz", ".md")):
        if len(columns) != 1:
            raise ValueError(f"{path}: a text file is one document: no prompt column")
        with _open_text(path) as f:
            text = "".join(_lines(f, path))
        if text:
            yield [text]
        return
    for vals in _rows(path, columns):
        yield [_text(path, c, v) for c, v in zip(columns, vals)]


def _messages(path: str, column: str, v: Any) -> list[Any]:
    """A record's `column` value, which must be a list of messages (dicts with a role)."""
    if isinstance(v, list) and all(isinstance(m, Mapping) and "role" in m for m in v):
        return v
    raise ValueError(
        f"{path}: column {column!r} holds {type(v).__name__}, not chat messages (a list of "
        "{'role': ..., 'content': ...} dicts)"
    )


def _chat_tokenizer(source: object) -> Any:
    """A transformers tokenizer to render chat templates, from what `tokenize(tokenizer=)` takes."""
    if hasattr(source, "apply_chat_template"):
        return source
    try:
        transformers: Any = importlib.import_module("transformers")
    except ImportError as e:
        raise ValueError(
            "forebay.ingest.tokenize(column=forebay.ingest.Chat(...)) renders the chat template "
            "with transformers: pip install transformers"
        ) from e
    if isinstance(source, (str, os.PathLike)):
        return transformers.AutoTokenizer.from_pretrained(
            local_path("forebay.ingest.tokenize", source)
        )
    if hasattr(source, "to_str"):
        return transformers.PreTrainedTokenizerFast(tokenizer_object=source)
    raise TypeError(
        f"forebay.ingest.tokenize: a tokenizer, a tokenizer.json path or a hub id, got {source!r}"
    )


def _overlaps(offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> list[int]:
    """1 for each token whose characters fall in a span, else 0."""
    out = []
    for s, e in offsets:
        out.append(int(any((s < b and e > a) if e > s else a <= s < b for a, b in spans)))
    return out


class _ChatRenderer:
    """Renders conversations through a chat template into ids and assistant masks."""

    def __init__(self, tok: Any, template: str | None) -> None:
        self.tok = tok
        self.template = template if template is not None else getattr(tok, "chat_template", None)
        if not self.template:
            raise ValueError(
                "forebay.ingest.tokenize: the tokenizer has no chat template: give "
                "forebay.ingest.Chat(template=)"
            )
        self.generation = _GENERATION.search(self.template) is not None
        if not self.generation and not getattr(self.tok, "is_fast", False):
            raise ValueError(
                "forebay.ingest.tokenize: masking by prefixes needs a fast tokenizer (its offsets)"
            )
        #: The special tokens, which end a turn when the template writes whitespace after them.
        self.ends = tuple(t for t in getattr(self.tok, "all_special_tokens", []) if t.strip()) or (
            "\0",
        )

    def _render(self, messages: list[Any], generation_prompt: bool = False) -> str:
        text = self.tok.apply_chat_template(
            messages,
            chat_template=self.template,
            tokenize=False,
            add_generation_prompt=generation_prompt,
        )
        assert isinstance(text, str)
        return text

    def _spans(self, path: str, messages: list[Any], whole: str) -> list[tuple[int, int]]:
        """The characters of `whole` that each assistant message adds (rendering prefixes)."""
        spans = []
        for k, m in enumerate(messages):
            if m.get("role") != "assistant":
                continue
            before, through = self._render(messages[:k], True), self._render(messages[: k + 1])
            if not (whole.startswith(through) and through.startswith(before)):
                raise ValueError(
                    f"{path}: the chat template does not render the first {k + 1} messages of a "
                    "conversation as a prefix of the whole: mark the assistant's output with "
                    "{% generation %} ... {% endgeneration %} in forebay.ingest.Chat(template=)"
                )
            added = through[len(before) :].rstrip()
            # Whitespace after an end-of-turn token separates turns: not the assistant's output.
            end = len(before) + len(added) if added.endswith(self.ends) else len(through)
            spans.append((len(before), end))
        return spans

    def docs(
        self, path: str, conversations: list[list[Any]]
    ) -> Iterator[tuple[list[int], list[int]]]:
        """Each conversation's ids and assistant mask."""
        if self.generation:
            r = self.tok.apply_chat_template(
                conversations,
                chat_template=self.template,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
            )
            yield from zip(r["input_ids"], r["assistant_masks"])
        else:
            texts = [self._render(c) for c in conversations]
            spans = [self._spans(path, c, t) for c, t in zip(conversations, texts)]
            e = self.tok(texts, add_special_tokens=False, return_offsets_mapping=True)
            yield from zip(
                e["input_ids"], (_overlaps(o, s) for o, s in zip(e["offset_mapping"], spans))
            )


class _ChatWriter:
    """Renders conversations through a chat template and writes them with their assistant masks."""

    def __init__(self, tokenizer: object, chat: Chat, dest: str, shard_mb: int) -> None:
        from forebay.ingest._megatron import ShardWriter

        self.r = _ChatRenderer(_chat_tokenizer(tokenizer), chat.template)
        dtype = np.uint16 if len(self.r.tok) <= 1 << 16 else np.int32
        self.w = ShardWriter(dest, np.dtype(dtype), loss=True, shard_bytes=max(shard_mb << 20, 1))

    def write(self, path: str, conversations: list[list[Any]]) -> None:
        for ids, mask in self.r.docs(path, conversations):
            if len(ids):
                self.w.write(np.asarray(ids, np.int64), np.asarray(mask, np.uint8))


def _tokenize_chat(
    dest: str, paths: Sequence[str], tokenizer: object, chat: Chat, shard_mb: int
) -> list[str]:
    """Write the conversations of `paths` as Megatron shards with assistant masks.

    Returns the shards' `.bin` paths."""
    w = _ChatWriter(tokenizer, chat, dest, shard_mb)
    try:
        for path in paths:
            if path.endswith((".txt", ".txt.gz", ".md")):
                raise ValueError(f"{path}: a text file holds no chat messages")
            batch: list[list[Any]] = []
            for (v,) in _rows(path, [chat.column]):
                batch.append(_messages(path, chat.column, v))
                if len(batch) == BATCH:
                    w.write(path, batch)
                    batch = []
            if batch:
                w.write(path, batch)
        return w.w.close()
    finally:
        w.w.abort()


def _tokenize_text(w: TokenShardWriter, paths: Sequence[str], columns: Sequence[str]) -> list[str]:
    """Write the documents of `paths`: their one field, or their prompt and response.

    Returns the shards' `.bin` paths."""
    batch: list[list[str]] = []

    def flush() -> None:
        if len(columns) == 1:
            w.write([r[0] for r in batch])
        else:
            w.write([r[1] for r in batch], prompts=[r[0] for r in batch])
        batch.clear()

    try:
        for path in paths:
            for rec in _records(path, columns):
                batch.append(rec)
                if len(batch) == BATCH:
                    flush()
        if batch:
            flush()
        shards, _documents, _tokens = w.close()
    finally:
        w.abort()
    return list(shards)


def tokenize(
    dataset_dir: str | os.PathLike[str],
    text_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    tokenizer: object,
    *,
    column: str | Chat | Preference = "text",
    prompt: str | None = None,
    eos: int | None = None,
    shard_mb: int = 1024,
    threads: int = 0,
    root_dir: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Tokenize text files into Megatron shards under `dataset_dir`, and index them.

    Args:
        dataset_dir: The local directory to write the dataset into. The shards (`00000.bin`,
            `00000.idx`, ...) are in a directory below its `data/`.
        text_paths: A glob (`**` recursive), or a list of paths in document order. Relative ones
            start from `root_dir`, or from the working directory without it.
        tokenizer: A transformers fast tokenizer, a `tokenizers.Tokenizer`, a tokenizer.json path or
            directory, or a Hugging Face hub id (as `forebay.text.Tokenizer` takes).
        column: The field of each record holding its text (its response, with `prompt`), a
            [`forebay.ingest.Chat`][forebay.ingest.Chat] spec: a field of conversations, rendered
            through the chat template, with a loss mask that counts the assistant turns' ids only,
            or a [`forebay.ingest.Preference`][forebay.ingest.Preference] spec: preference pairs,
            one table row each.
        prompt: The field holding each record's prompt, for supervised fine-tuning: the loss mask
            counts the response's ids only. `None` means pretraining text, in which every id counts.
        eos: The id appended to every document. `None` appends nothing. Not allowed with `Chat`,
            whose template ends each turn.
        shard_mb: The size of each shard, in MiB of ids.
        threads: Tokenizer threads for text columns. 0: one per core.
        root_dir: Where relative paths and patterns start: a directory. Absolute paths ignore it.
            `None` starts from the working directory.
        overwrite: Replace a dataset already at `dataset_dir`. Its files are deleted once the new
            dataset is complete.

    Returns:
        An `Indexed`: the dataset as `.dataset`, ready for `forebay.Plan`.

    Raises:
        FileExistsError: `dataset_dir` holds a dataset and `overwrite` is false, or files that are
            not a dataset's.
        ValueError: `dataset_dir` is not local, no files match, a file is of a kind it does not
            read, a record's value is not text (not chat messages, with `Chat`), or `Chat` or
            `Preference` comes with `prompt` or `eos`."""
    dataset_dir = path_str(dataset_dir)
    from forebay import _forebay
    from forebay.text import _tokenizer_json
    from forebay.index._tokens import index_tokens

    if "://" in dataset_dir:
        raise ValueError(
            "forebay.ingest.tokenize writes a local directory: copy it to the store afterwards"
        )
    files = path_str(text_paths) if isinstance(text_paths, os.PathLike) else text_paths
    resolve = resolver(dataset_dir, root_dir)
    if isinstance(files, str):
        pattern = resolve(files)
        paths = sorted(glob.glob(pattern, recursive=True))
        if not paths:
            raise no_match("forebay.ingest.tokenize", files, pattern, dataset_dir)
    else:
        paths = [resolve(path_str(f)) for f in files]
        if not paths:
            raise ValueError("forebay.ingest.tokenize(text_paths=): the list is empty")
    if isinstance(column, (Chat, Preference)) and (prompt is not None or eos is not None):
        raise ValueError(
            "forebay.ingest.tokenize: "
            + (
                "a Preference column takes no prompt= or eos=: give Preference(prompt=, eos_token=)"
                if isinstance(column, Preference)
                else "a Chat column takes no prompt= or eos=: the chat template marks the turns "
                "and ends them"
            )
        )
    if isinstance(column, Chat) and column.images is None and column.max_length is not None:
        raise ValueError(
            "forebay.ingest.Chat(max_length=) cuts conversations with images; Tokens("
            "seq_len=) cuts text conversations"
        )
    check_output("forebay.ingest.tokenize", dataset_dir, overwrite, sources=paths)
    with Output("forebay.ingest.tokenize", dataset_dir, overwrite) as out:
        if isinstance(column, Preference):
            return _tokenize_preference(out, paths, tokenizer, column)
        if isinstance(column, Chat) and column.images is not None:
            from forebay.ingest._vision import tokenize_vision

            return tokenize_vision(out, paths, tokenizer, column)
        if isinstance(column, Chat):
            shards = _tokenize_chat(out.path("tokens", ""), paths, tokenizer, column, shard_mb)
            if not shards:
                raise ValueError(f"forebay.ingest.tokenize: no conversations in {files!r}")
            return out.publish(lambda: index_tokens(out.root, shards, overwrite=True))
        columns = [column] if prompt is None else [prompt, column]
        shards = _tokenize_text(
            _forebay.TokenShardWriter(
                _tokenizer_json(tokenizer),
                out.path("tokens", ""),
                eos=eos,
                loss=prompt is not None,
                threads=threads,
                shard_bytes=shard_mb << 20,
            ),
            paths,
            columns,
        )
        if not shards:
            raise ValueError(f"forebay.ingest.tokenize: no documents in {files!r}")
        return out.publish(lambda: index_tokens(out.root, shards, overwrite=True))
