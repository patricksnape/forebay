r"""Text with every batch: a string column delivered as a list per batch.

The column (captions, prompts, transcripts) goes through deterministic per-use text ops and an
optional tokenizer. A column of lists of strings (several captions per image) arrives as each row's
items joined by newlines, the separator `Choice` and `Longest` split alternatives on.

```python
pipe = forebay.Pipeline(
    plan,
    forebay.Image(),
    forebay.Text(
        "txt",
        forebay.text.Choice("\n"),
        forebay.text.TagShuffle(keep=1),
        forebay.text.CaptionDropout(0.05),
        tokenizer=open_clip.get_tokenizer("ViT-B-32"),
    ),
).transform(forebay.RandomResizedCrop(224), forebay.HFlip())
# b["txt"]: list[str]; b["txt_tokens"] (forebay.keys.tokens_of("txt")): the tokenizer's output
for step, b in pipe.steps():
    ...
```

Ops run in order, each use drawing from (the sample's draw key, op), like
`forebay.geometric` / `forebay.augment`: the same captions for any rank layout, thread count or
resume. kohya sd-scripts semantics for the tag ops (`shuffle_caption`, `keep_tokens`,
`caption_tag_dropout_rate`, `caption_dropout_rate`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay._checks import fields, fraction
from forebay.random import batch_draws
from forebay._typing import Array, Batch, NDArray

if TYPE_CHECKING:
    from multiprocessing.pool import Pool

    from forebay import _forebay

    from forebay import Dataset, Pack


@dataclass(frozen=True)
class Choice:
    """Choose one of the alternative captions for an image with equal probability.

    Args:
        sep: The separator between alternatives.
    """

    sep: str = "\n"


@dataclass(frozen=True)
class Longest:
    """Select the longest alternative caption. If several have the same length, use the first.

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
    """Keep the first `keep` tags and drop each remaining tag independently with probability `p`.

    Args:
        p: Probability of dropping each tag.
        sep: The separator between tags.
        keep: Number of leading tags that are never dropped.

    Raises:
        ValueError: `p` is not from 0 to 1.
    """

    p: float = 0.1
    sep: str = ","
    keep: int = 0

    def __post_init__(self) -> None:
        fields(fraction, self, "p")


@dataclass(frozen=True)
class CaptionDropout:
    """With probability `p`, replace the entire caption with `replacement`.

    The default replacement is an empty string.

    Args:
        p: Probability of replacing the caption.
        replacement: The text that replaces it.

    Raises:
        ValueError: `p` is not from 0 to 1.
    """

    p: float = 0.1
    replacement: str = ""

    def __post_init__(self) -> None:
        fields(fraction, self, "p")


_OPS = (Choice, Longest, TagShuffle, TagDropout, CaptionDropout)
TextOp: TypeAlias = Choice | Longest | TagShuffle | TagDropout | CaptionDropout
"""A text op: `Choice`, `Longest`, `TagShuffle`, `TagDropout` or `CaptionDropout`."""


def _native(ops: Iterable[TextOp]) -> list[_forebay.TextOp]:
    """The ops as forebay_plan::text's spec ([forebay._forebay.TextOp], defined in Rust).

    Raises:
        TypeError: An op is not a text op."""
    from forebay._forebay import TextOp as T

    spec: list[T] = []
    for o in ops:
        if isinstance(o, Choice):
            spec.append(T.Choice(sep=o.sep))
        elif isinstance(o, Longest):
            spec.append(T.Longest(sep=o.sep))
        elif isinstance(o, TagShuffle):
            spec.append(T.TagShuffle(sep=o.sep, keep=int(o.keep)))
        elif isinstance(o, TagDropout):
            spec.append(T.TagDropout(p=float(o.p), sep=o.sep, keep=int(o.keep)))
        elif isinstance(o, CaptionDropout):
            spec.append(T.CaptionDropout(p=float(o.p), replacement=o.replacement))
        else:
            raise TypeError(f"text: unknown op {o!r}")
    return spec


def _ops(ops: Iterable[TextOp]) -> _forebay.TextOps:
    from forebay import _forebay

    return _forebay.TextOps(_native(ops))


def apply(text: str, ops: Iterable[TextOp], draw: int) -> str:
    """Apply `ops` to one use's text, drawing keyed by the use's draw key and the op index.

    Runs in Rust (forebay_plan::text).

    Args:
        text: The text.
        ops: The ops, run in order.
        draw: The use's draw key, an int64 as in `batch["draw"]`.

    Returns:
        The transformed text.

    Raises:
        TypeError: An op is not a text op.
    """
    return _ops(ops).apply(text, int(draw))


CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "forebay", "text")
"""Where decompressed text columns are cached for memory-mapping (one copy per node, shared by every
rank and process); override per call with `column_array(cache_dir=)`."""


def column_array(ds: Dataset | Pack, column: str, cache_dir: str | None = None) -> StringColumn:
    """A string column in row order, without a Python object per row.

    Manifest datasets keep high-cardinality strings zstd-compressed in `_forebay/text.arrow` (small
    at rest and on the wire); the first reader on a node decompresses the file once into `cache_dir`
    as flat files per column, and every process memory-maps them, so the page cache holds one
    decompressed copy per node. Lance datasets: the column from the Lance table. Other columns: from
    `rows.arrow`.

    Args:
        ds: The dataset or pack.
        column: The string column.
        cache_dir: Where to cache the decompressed text. `None` uses
            [`CACHE_DIR`][forebay.text.CACHE_DIR].

    Returns:
        The column, memory-mapped where the manifest keeps it compressed.

    Raises:
        ValueError: The dataset has no such column.
    """
    import hashlib

    from forebay import _forebay, _table
    from forebay.annotations import _manifest_scalars
    from forebay import _manifest as M

    endpoint = getattr(ds, "endpoint", None)
    src = (
        M.manifest_path(ds._root.rstrip("/") + "/_forebay", getattr(ds, "endpoint", None))
        + "/"
        + M.TEXT_FILE
    )
    size = None
    if not ds._root.startswith(("http://", "https://")):
        try:
            size = _table.size(src, endpoint)
        except FileNotFoundError:
            size = None
    if size is not None:
        stamp = f"{ds._root}|{size}|{_table.stat(src, endpoint)[1]}"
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
    """Random access to a string column stored as offsets and UTF-8 bytes (mapped or in memory).

    Rows become Python strings straight from the buffers (~0.3 ms per 256 random rows), with no
    Python object per row until a row is taken.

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
        data = (
            np.memmap(base + ".data", np.uint8, mode="r")
            if os.path.getsize(base + ".data")
            else np.zeros(0, np.uint8)
        )
        valid = (
            np.memmap(base + ".valid", np.uint8, mode="r")
            if os.path.exists(base + ".valid")
            else None
        )
        return cls(offs, data, valid)

    @classmethod
    def from_list(cls, values: Sequence[str | Sequence[str | None] | None]) -> StringColumn:
        """Build a column from Python strings (`None`: missing).

        A list of strings is its items joined by newlines.

        Args:
            values: The strings, or lists of strings."""

        def text(v: str | Sequence[str | None]) -> str:
            if isinstance(v, (list, tuple)):
                return "\n".join(x for x in v if x is not None)
            return str(v)

        enc = [b"" if v is None else text(v).encode() for v in values]
        offs = np.zeros(len(enc) + 1, np.int64)
        np.cumsum([len(b) for b in enc], out=offs[1:])
        valid = (
            None
            if all(v is not None for v in values)
            else np.asarray([v is not None for v in values], np.uint8)
        )
        return cls(offs, np.frombuffer(b"".join(enc), np.uint8), valid)

    def __len__(self) -> int:
        return len(self._offs) - 1

    def take_ops(self, rows: NDArray, draw_keys: NDArray, ops: _forebay.TextOps) -> list[str]:
        """The strings of `rows` with `ops` applied as uses at `draw_keys` (in Rust, read in place).

        Args:
            rows: int64 row indices.
            draw_keys: int64 draw keys (`batch["draw"]`), one per row.
            ops: The ops.
        """
        return ops.take(
            self._offs,
            self._data,
            self._valid,
            np.ascontiguousarray(rows, np.int64),
            np.ascontiguousarray(draw_keys, np.int64),
        )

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
            out.append(data[offs[i] : offs[i + 1]].tobytes().decode())
        return out


_WORKER_TOKENIZER: list[Callable[[Sequence[str]], Array] | None] = [None]


def local_path(where: str, source: str | os.PathLike[str]) -> str:
    """The path of a tokenizer given as a path or a Hugging Face hub id.

    Raises:
        FileNotFoundError: It does not exist and cannot be a hub id, which is `NAME` or
            `OWNER/NAME`."""
    path = os.path.expanduser(os.fspath(source))
    if os.path.exists(path):
        return path
    hub = re.fullmatch(r"\w[\w.-]*(/[\w.-]+)?", path) and not path.endswith(".json")
    if isinstance(source, os.PathLike) or not hub:
        raise FileNotFoundError(f"{where}: no tokenizer file or directory {path!r}")
    return path


def _tokenizer_json(source: object) -> str:
    """The tokenizer.json text of `source`.

    `source`: a transformers fast tokenizer (its backend_tokenizer), a tokenizers.Tokenizer, a path
    (a tokenizer.json, or a directory holding one) or a Hugging Face hub id (downloaded through
    huggingface_hub).
    """
    backend = getattr(source, "backend_tokenizer", None)
    if backend is not None:
        return str(backend.to_str())
    to_str = getattr(source, "to_str", None)
    if to_str is not None:
        return str(to_str())
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError(
            "forebay.text.Tokenizer: a tokenizer, a tokenizer.json path or a hub id, "
            f"got {source!r}"
        )
    path = local_path("forebay.text.Tokenizer", source)
    if os.path.isdir(path):
        path = os.path.join(path, "tokenizer.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"forebay.text.Tokenizer: no file {path!r}")
    if not os.path.exists(path):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ValueError(
                f"forebay.text.Tokenizer: {source!r} is no local file; "
                "install huggingface_hub to fetch it "
                "from the Hub, or pass a tokenizer.json path"
            ) from e
        path = hf_hub_download(str(source), "tokenizer.json")
    with open(path, encoding="utf-8") as f:
        return f.read()


class Tokenizer:
    """Tokenize text in Rust, with any Hugging Face tokenizer.

    Pass it to [`forebay.Text`][forebay.Text].

    ```python
    tokenizer = forebay.text.Tokenizer("bert-base-cased", max_length=77)
    ids = tokenizer(["a photo of a cat"])  # int64, (1, 77)

    # the same tokens as open_clip's ViT models
    tokenizer = forebay.text.Tokenizer.clip()
    ```

    It does not hold Python's GIL, so a pipeline tokenizes the next batch while your loop runs.
    Longer texts are cut, keeping the special tokens, and shorter ones are padded.

    Args:
        source: A fast tokenizer from transformers, a `tokenizers.Tokenizer`, a `tokenizer.json`
            file or its directory, or the name of a model on the Hugging Face Hub.
        max_length: The number of tokens per text.
        pad_id: The token that pads short texts.
        threads: The number of threads to use for one batch.
        attention_mask: When `True`, `forebay.Text` also emits
            `batch[forebay.keys.attention_mask_of(key)]` (int64, `1` for real tokens, `0` for pad).
        token_type_ids: When `True`, `forebay.Text` also emits
            `batch[forebay.keys.token_type_ids_of(key)]` (int64 zeros).

    Raises:
        TypeError: `source` has an unsupported type.
        ValueError: `source` is not a local file, and `huggingface_hub` is not installed."""

    def __init__(
        self,
        source: object,
        max_length: int,
        pad_id: int = 0,
        threads: int = 1,
        *,
        attention_mask: bool = False,
        token_type_ids: bool = False,
    ) -> None:
        from forebay import _forebay

        self._json, self.max_length, self.pad_id = (
            _tokenizer_json(source),
            int(max_length),
            int(pad_id),
        )
        self.threads = int(threads)
        self.attention_mask = bool(attention_mask)
        self.token_type_ids = bool(token_type_ids)
        self._t = _forebay.Tokenizer(
            self._json, max_length=self.max_length, pad_id=self.pad_id, threads=self.threads
        )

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

    def __reduce__(
        self,
        # Rebuilt from its tokenizer.json, e.g. for worker processes.
    ) -> tuple[Callable[..., Tokenizer], tuple[str, int, int, int, bool, bool]]:
        return (
            _from_json,
            (
                self._json,
                self.max_length,
                self.pad_id,
                self.threads,
                self.attention_mask,
                self.token_type_ids,
            ),
        )


def _from_json(
    json: str,
    max_length: int,
    pad_id: int,
    threads: int = 1,
    attention_mask: bool = False,
    token_type_ids: bool = False,
) -> Tokenizer:
    t = Tokenizer.__new__(Tokenizer)
    from forebay import _forebay

    t._json, t.max_length, t.pad_id, t.threads = json, max_length, pad_id, threads
    t.attention_mask, t.token_type_ids = bool(attention_mask), bool(token_type_ids)
    t._t = _forebay.Tokenizer(json, max_length=max_length, pad_id=pad_id, threads=threads)
    return t


def _worker_init(tokenizer: Callable[[Sequence[str]], Array]) -> None:
    _WORKER_TOKENIZER[0] = tokenizer


def _worker_tokenize(texts: Sequence[str]) -> tuple[str, NDArray]:
    tokenizer = _WORKER_TOKENIZER[0]
    # Set by _worker_init.
    assert tokenizer is not None
    out = tokenizer(texts)
    # A torch tensor goes back as an array: no shared-memory handles.
    if hasattr(out, "numpy"):
        return "torch", out.numpy()
    return "array", np.asarray(out)


class Text:
    """The pipeline stage of a `forebay.Text` source.

    `batch[key]` is the rows' texts after `ops`; with a tokenizer, `batch[out]`
    (`forebay.keys.tokens_of(key)`) is `tokenizer(texts)`, in `workers` processes when > 0 (the
    batch split into chunks; the tokenizer must pickle and return a tensor or array per text).

    Args:
        column: The string column.
        ops: The text ops, run in order.
        source: The dataset or pack the column is read from.
        tokenizer: A callable from a list of texts to an array or tensor, or an
            `forebay.text.Tokenizer`. `None`: no tokens.
        key: The batch key of the texts. `None`: the column's name.
        workers: Tokenizer processes. 0: tokenize in the calling process.

    Raises:
        TypeError: An op is not a text op.
    """

    def __init__(
        self,
        column: str,
        ops: Iterable[TextOp],
        source: Dataset | Pack,
        tokenizer: Callable[[Sequence[str]], Array] | Tokenizer | None = None,
        key: str | None = None,
        workers: int = 0,
    ) -> None:
        from forebay.keys import tokens_of

        for o in ops:
            if not isinstance(o, _OPS):
                raise TypeError(f"text: unknown op {o!r}")
        self.column, self.ops, self.source = column, tuple(ops), source
        self.key = key or column
        self.tokenizer, self.out = tokenizer, tokens_of(self.key)
        #: GIL-free host work (Tokenizer runs in Rust): the pipeline maps it a batch ahead.
        self.host_work = isinstance(tokenizer, Tokenizer)
        self.workers = int(workers)
        self._strings: StringColumn | None = None
        # Built on first use: a Rust object does not pickle.
        self._native: _forebay.TextOps | None = None
        self._pool: Pool | None = None

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        # A process pool does not pickle; a copy starts its own.
        d["_pool"] = None
        d["_native"] = None
        return d

    def close(self) -> None:
        """Stop the tokenizer workers (also done when the stage is garbage-collected)."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            # Interpreter shutdown.
            pass

    def _tokenize(self, texts: list[str]) -> Array:
        # Only called with a tokenizer.
        assert self.tokenizer is not None
        if self.workers <= 0 or len(texts) < 2 * self.workers:
            return self.tokenizer(texts)
        if self._pool is None:
            import multiprocessing as mp
            import sys
            import types

            # spawn: a fork must not inherit the CUDA context. Workers start while __main__ is a
            # stub, so an unguarded script is not re-run; Pool starts them all in its constructor.
            main = sys.modules["__main__"]
            sys.modules["__main__"] = types.ModuleType("__main__")
            try:
                self._pool = mp.get_context("spawn").Pool(
                    self.workers, initializer=_worker_init, initargs=(self.tokenizer,)
                )
            finally:
                sys.modules["__main__"] = main
        k = -(-len(texts) // self.workers)
        parts = self._pool.map(
            _worker_tokenize, [texts[i : i + k] for i in range(0, len(texts), k)]
        )
        arr = np.concatenate([a for _, a in parts])
        if parts[0][0] == "torch":
            import torch

            return torch.from_numpy(arr)
        return arr

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: the texts, and any tokenizer outputs."""
        if self.tokenizer is None:
            return (self.key,)
        from forebay.keys import attention_mask_of, token_type_ids_of

        out = [self.key, self.out]
        if isinstance(self.tokenizer, Tokenizer):
            if self.tokenizer.attention_mask:
                out.append(attention_mask_of(self.key))
            if self.tokenizer.token_type_ids:
                out.append(token_type_ids_of(self.key))
        return tuple(out)

    def __call__(self, batch: Batch) -> Batch:
        """Apply the ops (and tokenizer) to a batch.

        Args:
            batch: A batch with `row` and `draw` (the plan's columns).

        Returns:
            A copy of the batch with `batch[key]` the list of texts and, with a tokenizer,
            `batch[out]` the tokens.
        """
        if self._strings is None:
            self._strings = column_array(self.source, self.column)
        rows = np.asarray(batch["row"], np.int64).reshape(-1)
        pos = np.asarray(batch_draws(batch), np.int64).reshape(-1)
        if self._native is None:
            self._native = _ops(self.ops)
        texts = self._strings.take_ops(rows, pos, self._native)
        out = dict(batch)
        out[self.key] = texts
        if self.tokenizer is not None:
            toks = self._tokenize(texts)
            like = next(
                (
                    v
                    for v in batch.values()
                    if hasattr(v, "__dlpack__") and not isinstance(v, np.ndarray)
                ),
                None,
            )
            # As an array of the batch's library.
            raw_toks = toks if isinstance(toks, np.ndarray) else None
            if isinstance(toks, np.ndarray) and like is not None:
                from forebay._arrays import wrap_like

                toks = wrap_like(np.ascontiguousarray(toks), like)
            out[self.out] = toks
            if isinstance(self.tokenizer, Tokenizer) and (
                self.tokenizer.attention_mask or self.tokenizer.token_type_ids
            ):
                from forebay.keys import attention_mask_of, token_type_ids_of

                ids_np = raw_toks if raw_toks is not None else np.asarray(toks)
                if self.tokenizer.attention_mask:
                    am = (ids_np != self.tokenizer.pad_id).astype(np.int64)
                    if like is not None:
                        from forebay._arrays import wrap_like

                        am = wrap_like(np.ascontiguousarray(am), like)
                    out[attention_mask_of(self.key)] = am
                if self.tokenizer.token_type_ids:
                    tt = np.zeros_like(ids_np, dtype=np.int64)
                    if like is not None:
                        from forebay._arrays import wrap_like

                        tt = wrap_like(np.ascontiguousarray(tt), like)
                    out[token_type_ids_of(self.key)] = tt
        return out
