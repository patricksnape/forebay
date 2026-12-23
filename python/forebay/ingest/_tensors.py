"""`forebay.ingest.tensors`: safetensors files as one dataset of raw tensors."""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from forebay._indexed import Indexed
from forebay._output import check_output
from forebay._paths import path_str
from forebay.ingest._common import Progress, expand, shuffled

DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "U8": "uint8", "I64": "int64"}


def read_safetensors(
    path: str, keys: Sequence[str] | None
) -> dict[str, tuple[str, list[int], bytes]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out: dict[str, tuple[str, list[int], bytes]] = {}
        for k, v in header.items():
            if k == "__metadata__" or (keys and k not in keys):
                continue
            s, e = v["data_offsets"]
            f.seek(base + s)
            out[k] = (DTYPES.get(v["dtype"], v["dtype"]), v["shape"], f.read(e - s))
        return out


def tensors(
    dataset_dir: str | os.PathLike[str],
    tensor_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    keys: Sequence[str] | None = None,
    seed: int | None = 0,
    rows_per_batch: int = 64,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset from `.safetensors` files, such as cached latents and text embeddings.

    Each file is a row. Each of its tensors is a column of raw bytes (little endian, row-major)
    whose kind has the data type and shape, which [`forebay.Tensor`][forebay.Tensor] reads. Every
    file must hold the same tensors, with the same data types and shapes.

    ```python
    written = forebay.ingest.tensors("data/ds", "data/latents", keys=["latent", "text"])
    ```

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        tensor_paths: A file, a directory of `.safetensors` files, a glob, or a list of files and
            directories.
        keys: The tensors to write. `None` writes all those of the first file.
        seed: The seed of the random order the rows are written in. `None` keeps the order of
            `tensor_paths`.
        rows_per_batch: How many files are read at a time.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        overwrite: Replace a dataset already at `dataset_dir`. Its files are deleted once the new
            dataset is complete.

    Returns:
        An [`Indexed`][forebay.index.Indexed]: the written dataset as `.dataset`.

    Raises:
        FileExistsError: `dataset_dir` holds a dataset and `overwrite` is false, or files that are
            not a dataset's.
        FileNotFoundError: A path does not exist.
        ValueError: There are no files, or a file lacks a tensor or has it with another data type or
            shape than the first."""
    from forebay import writer
    from forebay.kinds import Kind
    from forebay.options import Codec, DType

    dataset_dir = path_str(dataset_dir)
    files: list[str] = []
    for p in expand("forebay.ingest.tensors(tensor_paths=)", tensor_paths, dataset_dir):
        files += (
            sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".safetensors"))
            if os.path.isdir(p)
            else [p]
        )
    if not files:
        raise ValueError(f"forebay.ingest.tensors: no .safetensors files in {tensor_paths!r}")
    check_output("forebay.ingest.tensors", dataset_dir, overwrite, endpoint, files)
    shuffled("forebay.ingest.tensors", files, seed)
    first = read_safetensors(files[0], keys)
    if absent := [k for k in keys or () if k not in first]:
        raise ValueError(f"forebay.ingest.tensors(keys=): {files[0]} has no {absent}")
    names = list(keys or sorted(first))
    spec: dict[str, tuple[str, list[int]]] = {k: (first[k][0], list(first[k][1])) for k in names}
    sch: dict[str, Any] = {"id": np.int64, "source": str, **{k: writer.Blob() for k in names}}

    def batches() -> Iterator[dict[str, Any]]:
        for s in range(0, len(files), rows_per_batch):
            chunk = files[s : s + rows_per_batch]
            data = [read_safetensors(f, names) for f in chunk]
            for f, d in zip(chunk, data):
                for k in names:
                    if k not in d:
                        raise ValueError(f"forebay.ingest.tensors: {f} has no {k!r}")
                    if (d[k][0], list(d[k][1])) != spec[k]:
                        raise ValueError(
                            f"forebay.ingest.tensors: {f}: {k} is {d[k][0]} {d[k][1]}, expected "
                            f"{spec[k]}"
                        )
            yield {
                "id": list(range(s, s + len(chunk))),
                "source": chunk,
                **{k: [d[k][2] for d in data] for k in names},
            }

    kinds = {
        k: Kind(Codec.RAW, dtype=DType(spec[k][0]), shape=tuple(int(x) for x in spec[k][1]))
        for k in names
    }
    progress = Progress("files", dataset_dir)
    written = writer.write(
        dataset_dir,
        sch,
        progress.counted(batches()),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.tensors",
        kinds=kinds,
    )
    progress.finish()
    return written
