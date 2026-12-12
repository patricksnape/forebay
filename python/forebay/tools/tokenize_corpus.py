"""Tokenize a text corpus into Megatron shards and index them: `forebay.index.tokenize`.

The documents of JSONL (`.jsonl`, `.jsonl.gz`), Parquet or text files (`.txt`: one document per file) are encoded
in parallel in Rust with any Hugging Face tokenizer, in file order, and written as Megatron `.bin` / `.idx` shards
(uint16 ids when the vocabulary fits, int32 otherwise). With `prompt=`, each document is a prompt and its response,
and a loss mask beside each shard (`.loss`, one byte per id) counts only the response's ids. The result is indexed
with `forebay.index.tokens`, ready for `Pipeline.tokens`.

```python
import forebay

indexed = forebay.index.tokenize("data/web-tok", "data/web/*.jsonl.gz", "gpt2", eos=50256)
```

Also a command: `python -m forebay.tools.tokenize_corpus DATASET FILES TOKENIZER [--column text] [--eos ID]`.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from collections.abc import Iterator, Sequence
from typing import IO, Any

from forebay._paths import location
from forebay.tools._indexed import Indexed

#: Documents per batch handed to the tokenizer.
BATCH = 4096


def _open_text(path: str) -> IO[str]:
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def _text(path: str, column: str, v: Any) -> str:
    """A record's `column` value, which must be text.

    A structured value (chat messages, a dict) or a number has no single rendering, and `str()` of it would
    tokenize its Python representation."""
    if isinstance(v, str):
        return v
    raise ValueError(f"{path}: column {column!r} holds {type(v).__name__}, not text: render structured records "
                     "(chat messages through the tokenizer's chat template, for example) to text first")


def _records(path: str, columns: Sequence[str]) -> Iterator[list[str]]:
    """Each document of `path` as its `columns`' strings."""
    if path.endswith((".jsonl", ".jsonl.gz", ".json.gz", ".ndjson")):
        with _open_text(path) as f:
            for line in f:
                if line.strip():
                    row: dict[str, Any] = json.loads(line)
                    yield [_text(path, c, row[c]) for c in columns]
    elif path.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ValueError("forebay.index.tokenize: reading Parquet needs pyarrow") from e
        for batch in pq.ParquetFile(path).iter_batches(columns=list(columns), batch_size=BATCH):
            cols = [batch.column(c).to_pylist() for c in columns]
            yield from ([_text(path, c, v) for c, v in zip(columns, vals)] for vals in zip(*cols))
    elif path.endswith((".txt", ".txt.gz", ".md")):
        if len(columns) != 1:
            raise ValueError(f"{path}: a text file is one document: no prompt column")
        with _open_text(path) as f:
            yield [f.read()]
    else:
        raise ValueError(f"{path}: forebay.index.tokenize reads .jsonl(.gz), .parquet and .txt files")


def tokenize(dataset_uri: str, files: str | Sequence[str], tokenizer: object, column: str = "text",
             prompt: str | None = None, eos: int | None = None, shard_mb: int = 1024,
             threads: int = 0) -> Indexed:
    """Tokenize text files into Megatron shards under `dataset_uri`, and index them.

    Args:
        dataset_uri: The local directory to write the shards (`00000.bin`, `00000.idx`, ...) and manifest into.
        files: A glob (`**` recursive), or a list of paths in document order.
        tokenizer: A transformers fast tokenizer, a `tokenizers.Tokenizer`, a tokenizer.json path or directory,
            or a Hugging Face hub id (as `forebay.text.Tokenizer` takes).
        column: The field of each record holding its text (its response, with `prompt`).
        prompt: The field holding each record's prompt, for supervised fine-tuning: the loss mask counts the
            response's ids only. `None`: pretraining text, every id counts.
        eos: The id appended to every document. `None`: none.
        shard_mb: The size of each shard, in MiB of ids.
        threads: Tokenizer threads. 0: one per core.

    Returns:
        An `Indexed`: the dataset as `.dataset`, ready for `forebay.Plan`.

    Raises:
        ValueError: `dataset_uri` is not local, no files match, or a file is of a kind it does not read."""
    from forebay import _forebay
    from forebay.text import _tokenizer_json
    from forebay.tools.index_tokens import index_tokens

    if "://" in dataset_uri:
        raise ValueError("forebay.index.tokenize writes a local directory: copy it to the store afterwards")
    dest = location(dataset_uri)
    paths = sorted(glob.glob(files, recursive=True)) if isinstance(files, str) else [os.fspath(f) for f in files]
    if not paths:
        raise ValueError(f"forebay.index.tokenize: no files from {files!r}")
    w = _forebay.TokenShardWriter(_tokenizer_json(tokenizer), dest, eos=eos, loss=prompt is not None,
                                  threads=threads, shard_bytes=shard_mb << 20)
    columns = [column] if prompt is None else [prompt, column]
    batch: list[list[str]] = []

    def flush() -> None:
        if prompt is None:
            w.write([r[0] for r in batch])
        else:
            w.write([r[1] for r in batch], prompts=[r[0] for r in batch])
        batch.clear()

    for path in paths:
        for rec in _records(path, columns):
            batch.append(rec)
            if len(batch) == BATCH:
                flush()
    if batch:
        flush()
    shards, _documents, _tokens = w.close()
    if not shards:
        raise ValueError(f"forebay.index.tokenize: no documents in {files!r}")
    return index_tokens(dest, shards)


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: `python -m forebay.tools.tokenize_corpus DATASET FILES TOKENIZER`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("files")
    ap.add_argument("tokenizer")
    ap.add_argument("--column", default="text")
    ap.add_argument("--prompt")
    ap.add_argument("--eos", type=int)
    ap.add_argument("--shard-mb", type=int, default=1024)
    a = ap.parse_args(argv)
    ix = tokenize(a.dataset, a.files, a.tokenizer, a.column, a.prompt, a.eos, a.shard_mb)
    print(f"{ix.dataset.uri}: {ix.rows} rows, {ix.manifest_path}")


if __name__ == "__main__":
    main()
