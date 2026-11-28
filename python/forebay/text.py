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

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay._typing import Array, Batch, NDArray

if TYPE_CHECKING:
    from multiprocessing.pool import Pool

    from forebay import Dataset, Pack

#: A pyarrow array / chunked array (pyarrow has no type stubs).
PaArray: TypeAlias = Any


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
TextOp: TypeAlias = Choice | TagShuffle | TagDropout | CaptionDropout


def _split(s: str, sep: str) -> list[str]:
    return [t.strip() for t in s.split(sep)] if s else []


def _rng(seed: int, position: int, op: int) -> np.random.Generator:
    return np.random.default_rng([seed & 0xFFFFFFFF, seed >> 32, int(position), op])


def apply(text: str, ops: Iterable[TextOp], seed: int, position: int) -> str:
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


#: Where decompressed text columns are cached for memory-mapping (one copy per node, shared by
#: every rank and process); override per call with column_array(cache_dir=).
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "forebay", "text")


def column_array(ds: Dataset | Pack, column: str, cache_dir: str | None = None) -> PaArray:
    """String column `column` as a pyarrow ChunkedArray in row order, without a Python object per
    row. Manifest datasets keep high-cardinality strings zstd-compressed in _forebay/text.arrow
    (small at rest and on the wire); the first reader on a node decompresses the file once into
    `cache_dir` (atomic rename), and every process memory-maps that copy, so the page cache holds
    one decompressed copy per node. Lance datasets: the column from the Lance table. Older
    manifests: rows.arrow."""
    import hashlib

    import pyarrow as pa
    import pyarrow.ipc as ipc

    from forebay.annotations import _fs, _is_lance, _lance
    from forebay.tools import _manifest as M

    if _is_lance(ds):
        return _lance(ds).to_table(columns=[column]).column(0)
    mdir = ds.uri.rstrip("/") + "/_forebay"
    fs, root = _fs(ds)
    src = root.rstrip("/") + "/_forebay/" + M.TEXT_FILE
    info = None
    if not ds.uri.startswith(("http://", "https://")):
        info = fs.get_file_info(src)
    if info is not None and info.type.name == "File":
        stamp = f"{ds.uri}|{info.size}|{info.mtime_ns if info.mtime_ns is not None else ''}"
        d = cache_dir or CACHE_DIR
        path = os.path.join(d, hashlib.sha1(stamp.encode()).hexdigest() + ".arrow")
        if not os.path.exists(path):
            os.makedirs(d, exist_ok=True)
            t = M.read_text_table(mdir, getattr(ds, "endpoint", None))
            if t is None:
                raise FileNotFoundError(f"{src}: no text table")
            tmp = f"{path}.{os.getpid()}.tmp"
            with ipc.new_file(tmp, t.schema) as w:  # uncompressed: memory-mappable
                for b in t.to_batches(max_chunksize=M.TEXT_BATCH):
                    w.write_batch(b)
            os.replace(tmp, path)
        t = ipc.open_file(pa.memory_map(path)).read_all()
        if column in t.column_names:
            return t.column(column)
    from forebay.annotations import _manifest_scalars

    t = _manifest_scalars(ds)
    if column not in t.column_names:
        raise ValueError(f"text: no column {column!r} (have {t.column_names})")
    return t.column(column)


def column_strings(ds: Dataset | Pack, column: str) -> list[str]:
    """`column_array` as a Python list (small datasets, tests)."""
    return ["" if v is None else str(v) for v in column_array(ds, column).to_pylist()]


class StringColumn:
    """Random access to a (memory-mapped, chunked) Arrow string column: rows -> Python strings
    straight from each chunk's offset / data buffers (ChunkedArray.take across many chunks cost
    ~60 ms per 256 random rows; this ~0.3 ms)."""

    def __init__(self, col: PaArray) -> None:
        import pyarrow as pa

        chunks = col.chunks if isinstance(col, pa.ChunkedArray) else [col]
        self._parts: list[tuple[NDArray, memoryview, NDArray | None]] = []
        starts = [0]
        for c in chunks:
            large = pa.types.is_large_string(c.type)
            _, ob, db = c.buffers()
            dt = np.int64 if large else np.int32
            offs = np.frombuffer(ob, dt, count=len(c) + 1, offset=c.offset * np.dtype(dt).itemsize)
            data = memoryview(db) if db is not None else memoryview(b"")
            valid = None if c.null_count == 0 else np.asarray(c.is_valid())
            self._parts.append((offs, data, valid))
            starts.append(starts[-1] + len(c))
        self._starts = np.asarray(starts, np.int64)
        self._col = col

    def __len__(self) -> int:
        return int(self._starts[-1])

    def take(self, rows: Sequence[int] | NDArray) -> list[str]:
        rows = np.asarray(rows, np.int64).reshape(-1)
        k = np.searchsorted(self._starts, rows, side="right") - 1
        out: list[str] = []
        for r, c in zip(rows.tolist(), k.tolist()):
            offs, data, valid = self._parts[c]
            i = r - int(self._starts[c])
            if valid is not None and not valid[i]:
                out.append("")
                continue
            out.append(bytes(data[offs[i]:offs[i + 1]]).decode())
        return out


_WORKER_TOKENIZER: list[Callable[[Sequence[str]], Array] | None] = [None]


def _tokenizer_json(source: object) -> str:
    """tokenizer.json text of `source`: a transformers fast tokenizer (its backend_tokenizer), a
    tokenizers.Tokenizer, a path (a tokenizer.json, or a directory holding one) or a Hugging Face
    hub id (downloaded through huggingface_hub)."""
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
    """A Hugging Face tokenizer (any tokenizer.json) run in Rust for the text stage: whole batches
    encoded with the GIL released (on the calling thread: a pipeline maps the text stage a batch
    ahead on a helper thread; `threads` > 1: a pool of its own for standalone batches), int64
    [len(texts), max_length], truncated keeping the special tokens and padded with pad_id. `source`: a transformers fast tokenizer, a
    tokenizers.Tokenizer, a tokenizer.json path / directory or a hub id.

        .text("txt", tokenizer=fb.Tokenizer.clip())  # open_clip's ViT tokenization, 77 tokens
    """

    def __init__(self, source: object, max_length: int, pad_id: int = 0, threads: int = 1) -> None:
        from forebay import _forebay

        self._json, self.max_length, self.pad_id = _tokenizer_json(source), int(max_length), int(pad_id)
        self.threads = int(threads)
        self._t = _forebay.Tokenizer(self._json, max_length=self.max_length, pad_id=self.pad_id, threads=self.threads)

    @classmethod
    def clip(cls, context_length: int = 77, threads: int = 1) -> Tokenizer:
        """OpenAI CLIP's BPE (open_clip's tokenizer for the OpenAI-style models): start / end tokens,
        zero padding to context_length."""
        return cls("openai/clip-vit-base-patch32", context_length, pad_id=0, threads=threads)

    def __call__(self, texts: Iterable[object]) -> NDArray:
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
    """A pipeline map stage (Pipeline.text): batch[column] = the rows' texts after `ops`; with a
    tokenizer, batch[out] = tokenizer(texts), in `workers` processes when > 0 (the batch split
    into chunks; the tokenizer must pickle and return a tensor or array per text)."""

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
        """Stop the tokenizer workers (also when the stage is garbage-collected)."""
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
        if self._strings is None:
            self._strings = StringColumn(column_array(self.source, self.column))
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
