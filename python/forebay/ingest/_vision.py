"""Conversations with images: `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...))`.

Each record is a conversation whose messages hold image placeholders, and a list of its images. A
conversation is rendered and masked as `forebay.ingest.Chat` renders text conversations; then each
placeholder is expanded into the ids the vision-language model's processor gives an image of that
size, and the images are written beside the ids with the sizes the processor's rule resizes them to.
`forebay.Image(forebay.ingest.Chat.IMAGES)` reads them as the processor's pixels: its patches
(`select=forebay.Patches()`), and the whole images.
"""

from __future__ import annotations

import importlib
import io
import math
import os
import struct
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay._indexed import Indexed
from forebay._output import Output
from forebay.kinds import Kind
from forebay.options import Codec, DType
from forebay.text import local_path

if TYPE_CHECKING:
    from forebay.ingest._tokenize import Chat

#: The processors' bound on a resized image's side.
_MAX_SIDE = 4096
_MAGIC = b"FBTL"


def _processor(source: object) -> Any:
    """A transformers processor with an image processor, from what `tokenize(tokenizer=)` takes."""
    if hasattr(source, "image_processor") and hasattr(source, "tokenizer"):
        return source
    if isinstance(source, (str, os.PathLike)):
        try:
            transformers: Any = importlib.import_module("transformers")
        except ImportError as e:
            raise ValueError(
                "forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...)) needs "
                "transformers: pip install transformers"
            ) from e
        p = transformers.AutoProcessor.from_pretrained(
            local_path("forebay.ingest.tokenize", source)
        )
        if hasattr(p, "image_processor"):
            return p
    raise TypeError(
        "forebay.ingest.tokenize: forebay.ingest.Chat(images=) takes a vision-language model's "
        "processor (transformers AutoProcessor) or its hub id or directory as the tokenizer, got "
        f"{source!r}"
    )


def _longest_edge(size: Any) -> int | None:
    """The `longest_edge` of a processor's size, a mapping or transformers' `SizeDict`, or None."""
    # (a SizeDict has a mapping's `get` and is not a Mapping)
    edge = size.get("longest_edge") if hasattr(size, "get") else None
    return None if edge is None else int(edge)


class _Rule:
    """The resize-and-split rule of an Idefics3-family image processor (SmolVLM, Idefics3)."""

    def __init__(self, ip: Any) -> None:
        kind = type(ip).__name__
        longest = _longest_edge(getattr(ip, "size", None))
        tile = _longest_edge(getattr(ip, "max_image_size", None))
        if longest is None or tile is None or not hasattr(ip, "do_image_splitting"):
            raise ValueError(
                f"forebay.ingest.Chat(images=): the image processor {kind} is not one forebay "
                "delivers pixels for: those that resize to a longest edge and split into square "
                "tiles (Idefics3ImageProcessor: SmolVLM, Idefics3)"
            )
        self.resize = bool(getattr(ip, "do_resize", True))
        self.longest = longest
        self.tile = tile
        self.split = bool(ip.do_image_splitting)

    def sizes(self, w: int, h: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """((width, height) after the first resize, after the second, (rows, cols) of tiles).

        0 0: none."""
        if self.resize:
            if w >= h:
                w1, h1 = self.longest, int(self.longest / (w / h))
                h1 += h1 % 2
            else:
                h1, w1 = self.longest, int(self.longest * (w / h))
                w1 += w1 % 2
            h1, w1 = max(h1, 1), max(w1, 1)
            if w1 >= h1 and w1 > _MAX_SIDE:
                w1, h1 = _MAX_SIDE, max(int(_MAX_SIDE / (w1 / h1)), 1)
            elif h1 > w1 and h1 > _MAX_SIDE:
                w1, h1 = max(int(_MAX_SIDE * (w1 / h1)), 1), _MAX_SIDE
        else:
            w1, h1 = w, h
        t = self.tile
        if not self.split:
            return (w1, h1), (t, t), (0, 0)
        if w1 >= h1:
            w2 = math.ceil(w1 / t) * t
            h2 = math.ceil(int(w2 / (w1 / h1)) / t) * t
        else:
            h2 = math.ceil(h1 / t) * t
            w2 = math.ceil(int(h2 * (w1 / h1)) / t) * t
        grid = (h2 // t, w2 // t) if (h2 > t or w2 > t) else (0, 0)
        return (w1, h1), (w2, h2), grid


class _Expansion:
    """The ids a processor puts in place of one image placeholder, for each image size.

    Each size is probed once."""

    def __init__(self, proc: Any, rule: _Rule) -> None:
        self.proc, self.rule = proc, rule
        self.token = str(getattr(proc, "image_token", "<image>"))
        tok = proc.tokenizer
        self.id = int(tok.convert_tokens_to_ids(self.token))
        self.seq_len = getattr(proc, "image_seq_len", None)
        bare = list(tok(self.token, add_special_tokens=False)["input_ids"])
        if bare.count(self.id) != 1:
            raise ValueError(
                f"forebay.ingest.Chat(images=): the image placeholder {self.token!r} is not one "
                "token"
            )
        self.prefix, self.suffix = bare[: bare.index(self.id)], bare[bare.index(self.id) + 1 :]
        self.cache: dict[tuple[int, int], list[int]] = {}

    def __call__(self, w: int, h: int) -> list[int]:
        got = self.cache.get((w, h))
        if got is not None:
            return got
        from PIL import Image

        ids = list(
            self.proc(
                text=[self.token], images=[[Image.new("RGB", (w, h))]], add_special_tokens=False
            )["input_ids"][0]
        )
        p, s = len(self.prefix), len(self.suffix)
        if ids[:p] != self.prefix or (s and ids[-s:] != self.suffix):
            raise ValueError(
                "forebay.ingest.Chat(images=): the processor changes the text around an image"
            )
        e = ids[p : len(ids) - s]
        _, _, (rows, cols) = self.rule.sizes(w, h)
        frames = rows * cols + 1 if rows else 1
        if self.seq_len is not None and e.count(self.id) != int(self.seq_len) * frames:
            raise ValueError(
                f"forebay.ingest.Chat(images=): the processor gives a {w}x{h} image "
                f"{e.count(self.id)} image tokens, not {int(self.seq_len) * frames} ({frames} "
                f"tiles of {self.seq_len}): its resize rule is not the one forebay delivers pixels "
                "for"
            )
        self.cache[(w, h)] = e
        return e


def _image_bytes(path: str, column: str, v: Any) -> bytes:
    """An image of a record: a path (relative to its file), bytes, or a `{"bytes", "path"}` dict."""
    if isinstance(v, Mapping):
        v = v.get("bytes") or v.get("path")
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    if isinstance(v, (str, os.PathLike)):
        p = os.fspath(v)
        if not os.path.isabs(p):
            p = os.path.join(os.path.dirname(os.path.abspath(path)), p)
        with open(p, "rb") as f:
            return f.read()
    raise ValueError(
        f"{path}: column {column!r} holds {type(v).__name__}: images are paths, bytes or "
        "{'bytes': ..., 'path': ...} dicts"
    )


def _container(
    tile: int,
    images: Sequence[
        tuple[bytes, tuple[int, int], tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]
    ],
) -> bytes:
    """A row's images as the `chat_images` decoder reads them."""
    head = [_MAGIC, struct.pack("<III", 1, tile, len(images))]
    for b, (w, h), ((w1, h1), (w2, h2), (r, c)) in images:
        head.append(struct.pack("<Q8I", len(b), w, h, w1, h1, w2, h2, r, c))
    return b"".join(head + [b for b, _, _ in images])


def tokenize_vision(
    dest: Output, chat_paths: Sequence[str], tokenizer: object, chat: Chat
) -> Indexed:
    """Write the conversations with images of `chat_paths` as a table of ids, masks and images.

    The table is indexed."""
    from PIL import Image

    from forebay.index._files import File, index_table
    from forebay.ingest._tokenize import _ChatRenderer, _messages, _rows

    assert chat.images is not None
    if chat.max_length is not None and chat.max_length < 1:
        raise ValueError(f"forebay.ingest.Chat(max_length=): {chat.max_length} is not positive")
    proc = _processor(tokenizer)
    rule = _Rule(proc.image_processor)
    expand = _Expansion(proc, rule)
    render = _ChatRenderer(
        proc.tokenizer,
        chat.template if chat.template is not None else getattr(proc, "chat_template", None),
    )
    cols: dict[str, list[Any]] = {c: [] for c in chat.COLUMNS}
    cols[chat.IMAGES] = []
    blob = dest.path("images", ".bin")
    at = 0
    with open(blob, "wb") as out:
        for path in chat_paths:
            if path.endswith((".txt", ".txt.gz", ".md")):
                raise ValueError(f"{path}: a text file holds no chat messages")
            for msgs, imgs in _rows(path, [chat.column, chat.images]):
                msgs = _messages(path, chat.column, msgs)
                imgs = [] if imgs is None else list(imgs)
                ((ids, mask),) = render.docs(path, [msgs])
                if ids.count(expand.id) != len(imgs):
                    raise ValueError(
                        f"{path}: a conversation has {ids.count(expand.id)} image placeholders "
                        f"({expand.token!r}) and {len(imgs)} images"
                    )
                data = [_image_bytes(path, chat.images, v) for v in imgs]
                sizes = [Image.open(io.BytesIO(b)).size for b in data]
                full: list[int] = []
                full_mask: list[int] = []
                spans: list[tuple[int, int]] = []
                k = 0
                for t, m in zip(ids, mask):
                    if t == expand.id:
                        e = expand(*sizes[k])
                        spans.append((len(full), len(full) + len(e)))
                        full += e
                        full_mask += [0] * len(e)
                        k += 1
                    else:
                        full.append(t)
                        full_mask.append(int(m))
                cut = len(full) if chat.max_length is None else min(len(full), chat.max_length)
                # An image cut through is dropped whole: the cut moves to its start.
                for (
                    s,
                    e_,
                ) in spans:
                    if s < cut < e_:
                        cut = s
                kept = [i for i, (_, e_) in enumerate(spans) if e_ <= cut]
                row = _container(
                    rule.tile, [(data[i], sizes[i], rule.sizes(*sizes[i])) for i in kept]
                )
                out.write(row)
                cols[chat.IMAGES].append((blob, at, len(row)))
                at += len(row)
                grids = [rule.sizes(*sizes[i])[2] for i in kept]
                cols["input_ids"].append(np.asarray(full[:cut], np.int64))
                cols["loss_mask"].append(np.asarray(full_mask[:cut], np.uint8))
                cols["image_starts"].append(np.asarray([spans[i][0] for i in kept], np.int64))
                cols["image_patches"].append(np.asarray([r * c for r, c in grids], np.int64))
                cols["image_index"].append(np.asarray(kept, np.int64))
    if not cols["input_ids"]:
        raise ValueError("forebay.ingest.tokenize: no conversations")
    kind = Kind(Codec.IMAGES, DType.UINT8, (None, 3, rule.tile, rule.tile))
    return dest.publish(
        lambda: index_table(
            dest.root, cols, file_columns={chat.IMAGES: File(kind=kind)}, overwrite=True
        )
    )
