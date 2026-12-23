"""Index tokenized corpora where they are.

Megatron `.bin`/`.idx`, NumPy `.npy`, datatrove `.ds` and raw token arrays. Each file is a stream of
token ids; the files of a dataset, in path order, are one stream (a file's end is a document's
end). Indexing reads only headers and sizes, and writes a manifest whose rows are pieces of the
files (at most `piece_mb` each), with a `tokens` blob column of the ids, its kind (`Codec.RAW`, the
ids' dtype), and the fields of `fields_from_path=`. Files with a document index get blob columns
that point into it: `doc_lengths` and `doc_index` (a Megatron `.idx`'s sequence lengths and document
indices) or `doc_ends` (a datatrove `.ds.index`); files with a loss mask beside them (one byte per
id: datatrove's `<file>.loss`, or `<stem>.loss` beside a `.bin`) get `loss_mask`.
`Tokens` reads the dataset.

```python
import forebay

forebay.index.tokens("data/web", "data/web/*.bin")  # Megatron, read in place
forebay.index.tokens(
    "data/mix",
    "data/mix/**/*.npy",
    # a `corpus` field per file
    fields_from_path=forebay.index.Template("{corpus}/**"),
)
# datatrove
forebay.index.tokens("data/fw", "data/fw/*.ds", dtype=forebay.DType.UINT16)
```

Also a command: `python -m forebay.tools.index_tokens MANIFEST_DIR PATTERN [--dtype uint16]`.
"""

from __future__ import annotations

import argparse
import enum
import os
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from forebay.options import DType
from forebay.tools import _manifest as M
from forebay.tools import _npy
from forebay.tools._indexed import Indexed, no_match, resolver, written_to
from forebay.tools._template import Template, canonical, common_dir, glob_root
from forebay._paths import location, path_str


class TokenFormat(enum.Enum):
    """How a token file stores its ids (`forebay.index.tokens(format=)`)."""

    MEGATRON = "megatron"
    """Megatron-LM / NeMo `.bin` with its `.idx`: the dtype comes from the index."""
    NUMPY = "numpy"
    """A one-dimensional `.npy` array: the dtype comes from its header."""
    DATATROVE = "datatrove"
    """datatrove's `.ds` (with `.ds.index`): headerless ids, `dtype=` required."""
    RAW = "raw"
    """Headerless ids (OLMo / Dolma `.npy`-named arrays, nanoGPT `.bin`): `dtype=` required."""


#: Megatron's index dtype codes (megatron.core.datasets.indexed_dataset.DType).
_MEGATRON_DTYPES = {1: DType.UINT8, 3: DType.INT16, 4: DType.INT32, 8: DType.UINT16}
_MEGATRON_MAGIC = b"MMIDIDX\x00\x00"
_TOKEN_DTYPES = (DType.UINT16, DType.UINT32, DType.INT32)
_ITEMSIZE = {DType.UINT16: 2, DType.UINT32: 4, DType.INT32: 4}


def _format_of(path: str) -> TokenFormat:
    if path.endswith(".bin"):
        return TokenFormat.MEGATRON
    if path.endswith(".npy"):
        return TokenFormat.NUMPY
    if path.endswith(".ds"):
        return TokenFormat.DATATROVE
    raise ValueError(f"{path}: give format= (a .bin is Megatron, .npy NumPy, .ds datatrove)")


#: A Megatron index's header bytes: magic, version, dtype code, sequence and document counts.
_MEGATRON_HEAD = len(_MEGATRON_MAGIC) + 8 + 1 + 8 + 8


def _megatron(bin_uri: str, endpoint: str | None) -> tuple[DType, str, int, int]:
    """(dtype, index URI, sequences, documents + 1) of a Megatron `.bin`'s `.idx`."""
    idx = bin_uri[: -len(".bin")] + ".idx"
    if _size_or_none(idx, endpoint) is None:
        raise FileNotFoundError(
            f"{bin_uri} has no {idx}, which a Megatron file needs. For a headerless array, such as "
            "nanoGPT writes, pass format=forebay.index.TokenFormat.RAW and its dtype="
        )
    with M.open_ranged(idx, endpoint, block=64) as f:
        head = f.read(_MEGATRON_HEAD)
    m = len(_MEGATRON_MAGIC)
    if head[:m] != _MEGATRON_MAGIC:
        raise ValueError(f"{idx}: not a Megatron index (no MMIDIDX header)")
    (version,) = struct.unpack("<Q", head[m : m + 8])
    if version != 1:
        raise ValueError(f"{idx}: Megatron index version {version} (forebay reads version 1)")
    code = head[m + 8]
    if code not in _MEGATRON_DTYPES:
        raise ValueError(f"{idx}: dtype code {code} is not a token dtype (uint16, int32)")
    sequences, documents = struct.unpack("<QQ", head[m + 9 : m + 25])
    return _MEGATRON_DTYPES[code], idx, int(sequences), int(documents)


def _size_or_none(uri: str, endpoint: str | None) -> int | None:
    """The size of `uri`, or None when it does not exist."""
    try:
        return M.sizes([uri], endpoint)[0]
    except (OSError, ValueError, RuntimeError):
        return None


def _datatrove_dtype(uri: str, endpoint: str | None) -> DType | None:
    """The ids' dtype from datatrove's `<file>.metadata` (`tokenizer|token_size`), else None."""
    if _size_or_none(uri + ".metadata", endpoint) is None:
        return None
    with M.open_ranged(uri + ".metadata", endpoint, block=4096) as f:
        first = f.read(4096).decode("utf-8", "replace").split("\n", 1)[0]
    size = first.rsplit("|", 1)[-1].strip()
    return {"2": DType.UINT16, "4": DType.UINT32}.get(size)


def _npy_header(uri: str, endpoint: str | None) -> tuple[DType, int]:
    """(dtype, header bytes) of a one-dimensional little-endian `.npy`."""
    try:
        h = _npy.read_header(uri, endpoint)
    except ValueError as e:
        raise ValueError(
            f"{e} (a headerless array is format=TokenFormat.RAW with dtype=)"
        ) from None
    if h.fortran_order or len(h.shape) != 1:
        raise ValueError(f"{uri}: a one-dimensional array of token ids, not shape {h.shape}")
    if h.big_endian:
        raise ValueError(f"{uri}: big-endian ids")
    if h.dtype is None:
        raise ValueError(f"{uri}: ids of dtype {h.descr}, not a number type")
    return h.dtype, h.data_offset


def index_tokens(
    manifest_dir: str | os.PathLike[str],
    file_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    format: TokenFormat | None = None,
    dtype: DType | None = None,
    fields_from_path: Template | None = None,
    piece_mb: int = 1024,
    files_dir: str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
) -> Indexed:
    """Index token files in place, one stream in path order, and write the dataset's manifest.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix.
        file_paths: A glob (`*`, `?`, `[`, `**`), or a list of paths / URLs in stream order.
            Relative ones start from `files_dir`, or from the working directory without it.
        format: How the files store ids. `None` goes by the extension (`.bin` Megatron, `.npy`
            NumPy, `.ds` datatrove).
        dtype: The ids' dtype (`forebay.DType.UINT16`, `UINT32` or `INT32`): required for raw files
            and for datatrove files without a `.metadata`, checked against the header otherwise.
        fields_from_path: Fields to read from each file's path (`forebay.index.Template`), such as
            the corpus a file belongs to, for `forebay.Mixture` and `where`.
        piece_mb: The largest row: files are split into rows of at most this many MiB (below 4096).
        files_dir: The directory, `s3://` or `http(s)://` prefix that relative paths and patterns
            start from. Absolute paths and URLs ignore it. All files must be in its store. With
            `None`, they start from the working directory, and the files are in the store of
            `manifest_dir`.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.

    Returns:
        An `Indexed`: the dataset as `.dataset`, ready for `forebay.Plan`, and the manifest version
        written as `.manifest_path`.

    Raises:
        ValueError: No files match, a header is not one `format` reads, the dtype is missing or
            differs between files, or a file is not a whole number of ids."""
    dataset_uri, out = written_to(manifest_dir, files_dir)
    dataset_uri = location(dataset_uri)
    files = path_str(file_paths) if isinstance(file_paths, os.PathLike) else file_paths
    path = fields_from_path
    if not 1 <= piece_mb < 4096:
        raise ValueError("index.tokens(piece_mb=): between 1 and 4095")
    if dtype is not None and dtype not in _TOKEN_DTYPES:
        raise ValueError(f"index.tokens(dtype=): one of {[d.name for d in _TOKEN_DTYPES]}")
    resolve = resolver(manifest_dir, files_dir)
    if isinstance(files, str):
        glob = any(c in files for c in "*?[")
        pattern = resolve(files)
        listed = (
            M.list_files(pattern, endpoint)
            if glob
            else list(zip([pattern], M.sizes([pattern], endpoint)))
        )
        root = (
            canonical(glob_root(pattern if "://" in pattern else pattern.replace(os.sep, "/")))
            if glob
            else common_dir([canonical(pattern)])
        )
        if not listed:
            raise no_match("forebay.index.tokens", files, pattern)
    else:
        uris = [resolve(path_str(u)) for u in files]
        listed = list(zip(uris, M.sizes(uris, endpoint)))
        root = common_dir([canonical(u) for u in uris])
    if not listed:
        raise ValueError("forebay.index.tokens(file_paths=): the list is empty")
    M.check_same_store(dataset_uri, [u for u, _ in listed])
    found: DType | None = None
    objects: list[str] = []
    idx_objects: list[str] = []
    blob: tuple[list[int], list[int], list[int]] = ([], [], [])
    ids: list[str] = []
    file_col: list[str] = []
    first_token: list[int] = []
    owner: list[int] = []
    loss_rows: list[tuple[int, int, int]] = []
    # Each file's document arrays: (object, offset, bytes) in its index file, or None.
    docs: list[dict[str, tuple[int, int, int]]] = []
    for i, (uri, size) in enumerate(listed):
        fmt = format or _format_of(uri)
        start = 0
        file_docs: dict[str, tuple[int, int, int]] = {}
        if fmt is TokenFormat.MEGATRON:
            dt, idx, sequences, documents = _megatron(uri, endpoint)
            if 12 * sequences + 8 * documents >= 1 << 32:
                raise ValueError(
                    f"{idx}: {sequences} sequences: split the file (its index arrays pass 4 GiB)"
                )
            # Index objects follow the token files.
            o = len(listed) + len(idx_objects)
            idx_objects.append(M.object_name(idx))
            file_docs = {
                "doc_lengths": (o, _MEGATRON_HEAD, 4 * sequences),
                "doc_index": (o, _MEGATRON_HEAD + 12 * sequences, 8 * documents),
            }
        elif fmt is TokenFormat.NUMPY:
            dt, start = _npy_header(uri, endpoint)
        else:
            found_dt = _datatrove_dtype(uri, endpoint) if fmt is TokenFormat.DATATROVE else None
            if dtype is None and found_dt is None:
                raise ValueError(f"index.tokens: {fmt.name} files store no dtype: give dtype=")
            given = found_dt if found_dt is not None else dtype
            assert given is not None
            dt = given
            n_index = (
                _size_or_none(uri + ".index", endpoint) if fmt is TokenFormat.DATATROVE else None
            )
            if n_index:
                if n_index >= 1 << 32:
                    raise ValueError(f"{uri}.index passes 4 GiB: split the file")
                idx_objects.append(M.object_name(uri + ".index"))
                file_docs = {"doc_ends": (len(listed) + len(idx_objects) - 1, 0, n_index)}
        docs.append(file_docs)
        if dt not in _TOKEN_DTYPES:
            raise ValueError(
                f"{uri}: ids of {dt.value}: forebay reads uint16, uint32 and int32 ids"
            )
        if dtype is not None and dt != dtype:
            raise ValueError(f"{uri}: ids of {dt.value}, dtype={dtype.value} given")
        if found is not None and dt != found:
            raise ValueError(
                f"{uri}: ids of {dt.value} after files of {found.value}: one dtype per dataset"
            )
        found = dt
        item = _ITEMSIZE[dt]
        body = size - start
        if body % item:
            raise ValueError(f"{uri}: {body} bytes is not a whole number of {dt.value} ids")
        objects.append(M.object_name(uri))
        # A loss mask beside the file: one byte per id.
        loss_uri = uri[: -len(".bin")] + ".loss" if fmt is TokenFormat.MEGATRON else uri + ".loss"
        loss_size = (
            _size_or_none(loss_uri, endpoint)
            if fmt in (TokenFormat.MEGATRON, TokenFormat.DATATROVE)
            else None
        )
        loss_obj = None
        if loss_size is not None:
            if loss_size != body // item:
                raise ValueError(
                    f"{loss_uri}: {loss_size} bytes for {body // item} ids (one byte per id)"
                )
            loss_obj = len(listed) + len(idx_objects)
            idx_objects.append(M.object_name(loss_uri))
        rel = canonical(uri)[len(root.rstrip("/")) + 1 :] if root else uri
        piece = (piece_mb << 20) // item * item
        for k, off in enumerate(range(0, max(body, 1), piece)):
            n = min(piece, body - off)
            if n <= 0:
                break
            blob[0].append(i)
            blob[1].append(start + off)
            blob[2].append(n)
            ids.append(f"{rel}:{k}")
            file_col.append(rel)
            first_token.append(off // item)
            owner.append(i)
            loss_rows.append((i, 0, 0) if loss_obj is None else (loss_obj, off // item, n // item))
    assert found is not None
    # (the index objects follow the token files in `objects`, as their numbers above assume)
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {"tokens": blob}
    for col in sorted({c for d in docs for c in d}):
        loc: tuple[list[int], list[int], list[int]] = ([], [], [])
        for o in owner:
            obj, off, n = docs[o].get(col, (o, 0, 0))
            loc[0].append(obj)
            loc[1].append(off)
            loc[2].append(n)
        blobs[col] = loc
    if any(n for _, _, n in loss_rows):
        blobs["loss_mask"] = (
            [o for o, _, _ in loss_rows],
            [x for _, x, _ in loss_rows],
            [n for _, _, n in loss_rows],
        )
    objects += idx_objects
    scalars: dict[str, Any] = {
        "id": ids,
        "file": file_col,
        "first_token": np.asarray(first_token, np.int64),
    }
    if path is not None:
        per_file = path.columns(
            [canonical(u) for u, _ in listed], root.rstrip("/") + "/" if root else ""
        )
        scalars.update({c: [v[o] for o in owner] for c, v in per_file.items()})
    from forebay.kinds import Kind
    from forebay.options import Codec

    doc_dtypes = {
        "doc_lengths": DType.INT32,
        "doc_index": DType.INT64,
        "doc_ends": DType.UINT64,
        "loss_mask": DType.UINT8,
    }
    kinds = {
        "tokens": Kind(Codec.RAW, dtype=found),
        **{c: Kind(Codec.RAW, dtype=doc_dtypes[c]) for c in blobs if c != "tokens"},
    }
    return M.write_indexed(
        dataset_uri,
        blobs,
        scalars,
        objects,
        "forebay.tools.index_tokens",
        out,
        endpoint,
        kinds,
        categories=path.categories() if path is not None else (),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: `python -m forebay.tools.index_tokens MANIFEST_DIR PATTERN`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("manifest_dir")
    ap.add_argument("file_paths")
    ap.add_argument("--format", choices=[f.value for f in TokenFormat])
    ap.add_argument("--dtype", choices=[d.value for d in _TOKEN_DTYPES])
    ap.add_argument("--piece-mb", type=int, default=1024)
    ap.add_argument("--files-dir", help="what relative paths and patterns start from")
    ap.add_argument("--endpoint")
    a = ap.parse_args(argv)
    ix = index_tokens(
        a.manifest_dir,
        a.file_paths,
        format=TokenFormat(a.format) if a.format else None,
        dtype=DType(a.dtype) if a.dtype else None,
        piece_mb=a.piece_mb,
        files_dir=a.files_dir,
        endpoint=a.endpoint,
    )
    print(f"{ix.dataset.dataset_dir}: {ix.manifest_path}")


if __name__ == "__main__":
    main()
