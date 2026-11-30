r"""Text with every batch: a string column delivered as a list per batch.

The column (captions, prompts, transcripts) goes through deterministic per-use text ops and an optional
tokenizer. A column of lists of strings (several captions per image) arrives as each row's items joined by
newlines, the separator `Choice` and `Longest` split alternatives on.

```python
pipe = (forebay.Pipeline(plan).image(size=224)
        .text("txt", forebay.Choice("\n"), forebay.TagShuffle(keep=1), forebay.CaptionDropout(0.05),
              tokenizer=open_clip.get_tokenizer("ViT-B-32")))
for step, b in pipe:  # b["txt"]: list[str]; b["txt_tokens"]: the tokenizer's output
    ...
```

Ops run in order, each use drawing from (plan seed, the sample's stream position, op), like
`forebay.geometric` / `forebay.augment`: the same captions for any rank layout, thread count or
resume. kohya sd-scripts semantics for the tag ops (`shuffle_caption`, `keep_tokens`,
`caption_tag_dropout_rate`, `caption_dropout_rate`).
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay._typing import Array, Batch, NDArray

if TYPE_CHECKING:
    from multiprocessing.pool import Pool

    from forebay import Dataset, Pack



@dataclass(frozen=True)
class Choice:
    """Pick one of the caption's alternatives, uniformly (several captions per image).

    Args:
        sep: The separator between alternatives.
    """
    sep: str = "\n"


@dataclass(frozen=True)
class Longest:
    """Pick the longest of the caption's alternatives, the first of them on a tie.

    Args:
        sep: The separator between alternatives.
    """
    sep: str = "\n"


@dataclass(frozen=True)
class TagShuffle:
    """Shuffle the tags, keeping the first few in place (kohya `shuffle_caption` + `keep_tokens`).

    Args:
        sep: The separator between tags.
        keep: Number of leading tags that stay in place.
    """
    sep: str = ","
    keep: int = 0


@dataclass(frozen=True)
class TagDropout:
    """Drop each tag with a probability, never the first few (kohya `caption_tag_dropout_rate`).

    Args:
        p: Probability of dropping each tag.
        sep: The separator between tags.
        keep: Number of leading tags that are never dropped.
    """
    p: float = 0.1
    sep: str = ","
    keep: int = 0


@dataclass(frozen=True)
class CaptionDropout:
    """Replace the whole caption with a probability (kohya `caption_dropout_rate`; classifier-free guidance training).

    Args:
        p: Probability of replacing the caption.
        replacement: The text that replaces it.
    """
    p: float = 0.1
    replacement: str = ""


_OPS = (Choice, Longest, TagShuffle, TagDropout, CaptionDropout)
TextOp: TypeAlias = Choice | Longest | TagShuffle | TagDropout | CaptionDropout
"""A text op: `Choice`, `Longest`, `TagShuffle`, `TagDropout` or `CaptionDropout`."""


def _split(s: str, sep: str) -> list[str]:
    return [t.strip() for t in s.split(sep)] if s else []


def _rng(seed: int, position: int, op: int) -> np.random.Generator:
    return np.random.default_rng([seed & 0xFFFFFFFF, seed >> 32, int(position), op])


def apply(text: str, ops: Iterable[TextOp], seed: int, position: int) -> str:
    """Apply `ops` to one use's text, drawing keyed by seed, position and op index.

    Args:
        text: The text.
        ops: The ops, run in order.
        seed: The plan seed.
        position: The sample's stream position.

    Returns:
        The transformed text.

    Raises:
        TypeError: An op is not a text op.
    """
    for i, o in enumerate(ops):
        g = _rng(seed, position, 64 + i)
        if isinstance(o, Choice):
            alts = [a for a in text.split(o.sep) if a.strip()] or [text]
            text = alts[int(g.integers(len(alts)))].strip()
        elif isinstance(o, Longest):
            alts = [a for a in text.split(o.sep) if a.strip()] or [text]
            text = max(alts, key=len).strip()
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


CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "forebay", "text")
"""Where decompressed text columns are cached for memory-mapping (one copy per node, shared by every rank and
process); override per call with `column_array(cache_dir=)`."""


def column_array(ds: Dataset | Pack, column: str, cache_dir: str | None = None) -> StringColumn:
    """A string column in row order, without a Python object per row.

    Manifest datasets keep high-cardinality strings zstd-compressed in `_forebay/text.arrow` (small at rest
    and on the wire); the first reader on a node decompresses the file once into `cache_dir` as flat files
    per column, and every process memory-maps them, so the page cache holds one decompressed copy per node.
    Lance datasets: the column from the Lance table. Other columns: from `rows.arrow`.

    Args:
        ds: The dataset or pack.
        column: The string column.
        cache_dir: Where to cache the decompressed text. `None`: [`CACHE_DIR`][forebay.text.CACHE_DIR].

    Returns:
        The column, memory-mapped where the manifest keeps it compressed.

    Raises:
        ValueError: The dataset has no such column.
    """
    import hashlib

    from forebay import _forebay, _table
    from forebay.annotations import _is_lance, _lance_read, _manifest_scalars
    from forebay.tools import _manifest as M

    if _is_lance(ds):
        return StringColumn.from_list(_table.tolist(_lance_read(ds, [column])[column]))
    endpoint = getattr(ds, "endpoint", None)
    src = ds.uri.rstrip("/") + "/_forebay/" + M.TEXT_FILE
    size = None
    if not ds.uri.startswith(("http://", "https://")):
        try:
            size = _table.size(src, endpoint)
        except FileNotFoundError:
            size = None
    if size is not None:
        mtime = os.stat(M.split(src)[2]).st_mtime_ns if M.split(src)[0] == "file" else ""
        stamp = f"{ds.uri}|{size}|{mtime}"
        prefix = os.path.join(cache_dir or CACHE_DIR, hashlib.sha1(stamp.encode()).hexdigest())
        done = prefix + ".done"
        if not os.path.exists(done):
            os.makedirs(os.path.dirname(prefix), exist_ok=True)
            _forebay.arrow_text_files(_table.get(src, endpoint), prefix)
            with open(f"{done}.{os.getpid()}.tmp", "w") as f:
                f.write(stamp)
            os.replace(f"{done}.{os.getpid()}.tmp", done)
        if os.path.exists(f"{prefix}.{column}.offsets"):
            return StringColumn.mapped(f"{prefix}.{column}")
    t = _manifest_scalars(ds)
    if column not in t:
        raise ValueError(f"text: no column {column!r} (have {list(t)})")
    return StringColumn.from_list(_table.tolist(t[column]))


def column_strings(ds: Dataset | Pack, column: str) -> list[str]:
    """A string column as a Python list (small datasets, tests).

    Args:
        ds: The dataset or pack.
        column: The string column.

    Returns:
        The column's strings, `""` for missing values.
    """
    col = column_array(ds, column)
    return col.take(np.arange(len(col)))


class StringColumn:
    """Random access to a string column stored as offsets and UTF-8 bytes (memory-mapped or in memory).

    Rows become Python strings straight from the buffers (~0.3 ms per 256 random rows), with no Python object
    per row until a row is taken.

    Args:
        offsets: int64 offsets into `data`, one more than the rows.
        data: The UTF-8 bytes (uint8).
        valid: One flag per row (`None`: every row has a value).
    """

    def __init__(self, offsets: NDArray, data: NDArray, valid: NDArray | None = None) -> None:
        self._offs, self._data, self._valid = offsets, data, valid

    @classmethod
    def mapped(cls, base: str) -> StringColumn:
        """Memory-map the files `<base>.offsets / .data / .valid` (written by forebay's text cache).

        Args:
            base: The files' common prefix."""
        offs = np.memmap(base + ".offsets", np.int64, mode="r")
        data = (np.memmap(base + ".data", np.uint8, mode="r") if os.path.getsize(base + ".data")
                else np.zeros(0, np.uint8))
        valid = np.memmap(base + ".valid", np.uint8, mode="r") if os.path.exists(base + ".valid") else None
        return cls(offs, data, valid)

    @classmethod
    def from_list(cls, values: Sequence[str | Sequence[str | None] | None]) -> StringColumn:
        """Build a column from Python strings (`None`: missing); a list of strings is its items joined by newlines.

        Args:
            values: The strings, or lists of strings."""
        def text(v: str | Sequence[str | None]) -> str:
            if isinstance(v, (list, tuple)):
                return "\n".join(x for x in v if x is not None)
            return str(v)

        enc = [b"" if v is None else text(v).encode() for v in values]
        offs = np.zeros(len(enc) + 1, np.int64)
        np.cumsum([len(b) for b in enc], out=offs[1:])
        valid = None if all(v is not None for v in values) else np.asarray([v is not None for v in values], np.uint8)
        return cls(offs, np.frombuffer(b"".join(enc), np.uint8), valid)

    def __len__(self) -> int:
        return len(self._offs) - 1

    def take(self, rows: Sequence[int] | NDArray) -> list[str]:
        """The strings of `rows`, in that order (`""` for missing values).

        Args:
            rows: Row indices.
        """
        offs, data, valid = self._offs, self._data, self._valid
        out: list[str] = []
        for i in np.asarray(rows, np.int64).reshape(-1).tolist():
            if valid is not None and not valid[i]:
                out.append("")
                continue
            out.append(data[offs[i]:offs[i + 1]].tobytes().decode())
        return out


_WORKER_TOKENIZER: list[Callable[[Sequence[str]], Array] | None] = [None]


def _tokenizer_json(source: object) -> str:
    """The tokenizer.json text of `source`.

    `source`: a transformers fast tokenizer (its backend_tokenizer), a tokenizers.Tokenizer, a path (a
    tokenizer.json, or a directory holding one) or a Hugging Face hub id (downloaded through huggingface_hub).
    """
    backend = getattr(source, "backend_tokenizer", None)
    if backend is not None:
        return str(backend.to_str())
    to_str = getattr(source, "to_str", None)
    if to_str is not None:
        return str(to_str())
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError(f"forebay.Tokenizer: a tokenizer, a tokenizer.json path or a hub id, got {source!r}")
    path = os.fspath(source)
    if os.path.isdir(path):
        path = os.path.join(path, "tokenizer.json")
    if not os.path.exists(path):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ValueError(f"forebay.Tokenizer: {source!r} is no local file; install huggingface_hub to fetch it "
                             "from the Hub, or pass a tokenizer.json path") from e
        path = hf_hub_download(str(source), "tokenizer.json")
    with open(path, encoding="utf-8") as f:
        return f.read()


class Tokenizer:
    """A Hugging Face tokenizer (any tokenizer.json) run in Rust for the text stage.

    Whole batches are encoded with the GIL released (on the calling thread: a pipeline maps the text stage a
    batch ahead on a helper thread; `threads` > 1: a pool of its own for standalone batches). Calling it
    returns int64 `[len(texts), max_length]`, truncated keeping the special tokens and padded with `pad_id`.

    ```python
    .text("txt", tokenizer=forebay.Tokenizer.clip())  # open_clip's ViT tokenization, 77 tokens
    ```

    Args:
        source: A transformers fast tokenizer, a `tokenizers.Tokenizer`, a tokenizer.json path or directory,
            or a Hugging Face hub id (downloaded with `huggingface_hub`).
        max_length: Tokens per text.
        pad_id: The token id that pads short texts.
        threads: Threads of the tokenizer's own pool. 1: encode on the calling thread.

    Raises:
        TypeError: `source` is none of the above.
        ValueError: `source` is no local file and `huggingface_hub` is not installed.
    """

    def __init__(self, source: object, max_length: int, pad_id: int = 0, threads: int = 1) -> None:
        from forebay import _forebay

        self._json, self.max_length, self.pad_id = _tokenizer_json(source), int(max_length), int(pad_id)
        self.threads = int(threads)
        self._t = _forebay.Tokenizer(self._json, max_length=self.max_length, pad_id=self.pad_id, threads=self.threads)

    @classmethod
    def clip(cls, context_length: int = 77, threads: int = 1) -> Tokenizer:
        """OpenAI CLIP's BPE (open_clip's tokenizer for the OpenAI-style models).

        Start / end tokens, zero padding to `context_length`.

        Args:
            context_length: Tokens per text.
            threads: Threads of the tokenizer's own pool.

        Returns:
            A `Tokenizer` loaded from the Hub (`openai/clip-vit-base-patch32`).
        """
        return cls("openai/clip-vit-base-patch32", context_length, pad_id=0, threads=threads)

    def __call__(self, texts: Iterable[object]) -> NDArray:
        """Encode texts.

        Args:
            texts: The texts (each converted with `str`).

        Returns:
            An int64 array `[len(texts), max_length]`.
        """
        b, dt, shape = self._t.encode([str(t) for t in texts])
        return np.frombuffer(b, dt).reshape(shape)

    def __reduce__(self) -> tuple[Callable[..., Tokenizer], tuple[str, int, int, int]]:  # (rebuilt from its tokenizer.json: e.g. for worker processes)
        return (_from_json, (self._json, self.max_length, self.pad_id, self.threads))


def _from_json(json: str, max_length: int, pad_id: int, threads: int = 1) -> Tokenizer:
    t = Tokenizer.__new__(Tokenizer)
    from forebay import _forebay

    t._json, t.max_length, t.pad_id, t.threads = json, max_length, pad_id, threads
    t._t = _forebay.Tokenizer(json, max_length=max_length, pad_id=pad_id, threads=threads)
    return t


def _worker_init(tokenizer: Callable[[Sequence[str]], Array]) -> None:
    _WORKER_TOKENIZER[0] = tokenizer


def _worker_tokenize(texts: Sequence[str]) -> tuple[str, NDArray]:
    tokenizer = _WORKER_TOKENIZER[0]
    assert tokenizer is not None  # (set by _worker_init)
    out = tokenizer(texts)
    if hasattr(out, "numpy"):  # a torch tensor: sent back as an array (no shared-memory handles)
        return "torch", out.numpy()
    return "array", np.asarray(out)


class Text:
    """A pipeline map stage (`Pipeline.text`).

    `batch[column]` is the rows' texts after `ops`; with a tokenizer, `batch[out]` is `tokenizer(texts)`, in
    `workers` processes when > 0 (the batch split into chunks; the tokenizer must pickle and return a tensor or
    array per text).

    Args:
        column: The string column.
        ops: The text ops, run in order.
        seed: The plan seed.
        source: The dataset or pack the column is read from.
        tokenizer: A callable from a list of texts to an array or tensor, or an `forebay.Tokenizer`. `None`: no
            tokens.
        out: The batch key of the tokens. `None`: `<column>_tokens`.
        workers: Tokenizer processes. 0: tokenize in the calling process.

    Raises:
        TypeError: An op is not a text op.
    """

    def __init__(self, column: str, ops: Iterable[TextOp], seed: int, source: Dataset | Pack,
                 tokenizer: Callable[[Sequence[str]], Array] | Tokenizer | None = None, out: str | None = None,
                 workers: int = 0) -> None:
        for o in ops:
            if not isinstance(o, _OPS):
                raise TypeError(f"text: unknown op {o!r}")
        self.column, self.ops, self.seed, self.source = column, tuple(ops), seed, source
        self.tokenizer, self.out = tokenizer, out or f"{column}_tokens"
        #: GIL-free host work (forebay.Tokenizer runs in Rust): the pipeline maps it a batch ahead.
        self.host_work = isinstance(tokenizer, Tokenizer)
        self.workers = int(workers)
        self._strings: StringColumn | None = None
        self._pool: Pool | None = None

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["_pool"] = None  # (a process pool does not pickle; a copy starts its own)
        return d

    def close(self) -> None:
        """Stop the tokenizer workers (also done when the stage is garbage-collected)."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # (interpreter shutdown)
            pass

    def _tokenize(self, texts: list[str]) -> Array:
        assert self.tokenizer is not None  # (only called with a tokenizer)
        if self.workers <= 0 or len(texts) < 2 * self.workers:
            return self.tokenizer(texts)
        if self._pool is None:
            import multiprocessing as mp
            import sys
            import types

            # spawn: the parent holds a CUDA context, which a forked child must not inherit. A
            # spawned child re-runs the parent's main script unless it is guarded by
            # `if __name__ == "__main__"` (an unguarded training script would start again in
            # every worker): the workers start while __main__ is a stub, so they import only
            # forebay and the tokenizer's own module. multiprocessing.Pool starts every worker in
            # its constructor (concurrent.futures spawns on demand, some after the stub is gone).
            main = sys.modules["__main__"]
            sys.modules["__main__"] = types.ModuleType("__main__")
            try:
                self._pool = mp.get_context("spawn").Pool(self.workers, initializer=_worker_init,
                                                          initargs=(self.tokenizer,))
            finally:
                sys.modules["__main__"] = main
        k = -(-len(texts) // self.workers)
        parts = self._pool.map(_worker_tokenize, [texts[i:i + k] for i in range(0, len(texts), k)])
        arr = np.concatenate([a for _, a in parts])
        if parts[0][0] == "torch":
            import torch

            return torch.from_numpy(arr)
        return arr

    def __call__(self, batch: Batch) -> Batch:
        """Apply the ops (and tokenizer) to a batch.

        Args:
            batch: A batch with `row` and `position` (the plan's columns).

        Returns:
            A copy of the batch with `batch[column]` the list of texts and, with a tokenizer, `batch[out]` the
            tokens.
        """
        if self._strings is None:
            self._strings = column_array(self.source, self.column)
        rows = np.asarray(batch["row"], np.int64).reshape(-1)
        pos = np.asarray(batch["position"], np.int64).reshape(-1)
        raw = self._strings.take(rows)  # only this batch's strings
        texts = [apply(t, self.ops, self.seed, int(p)) for t, p in zip(raw, pos)]
        out = dict(batch)
        out[self.column] = texts
        if self.tokenizer is not None:
            toks = self._tokenize(texts)
            like = next((v for v in batch.values() if hasattr(v, "__dlpack__") and not isinstance(v, np.ndarray)), None)
            if isinstance(toks, np.ndarray) and like is not None:  # (as an array of the batch's library)
                from forebay.arrays import wrap_like

                toks = wrap_like(np.ascontiguousarray(toks), like)
            out[self.out] = toks
        return out
