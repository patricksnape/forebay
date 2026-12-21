r"""Build a forebay tensor dataset from safetensors files.

E.g. cached VAE latents and text
embeddings, one file per sample, as musubi-tuner / finetrainers write them).

    python -m forebay.tools.ingest_tensors DATASET_DIR FILE_OR_DIR... [--keys latent,text] \
        [--seed 0]

Each tensor key becomes a blob column of its raw bytes (little endian, row-major), stored in the
media files (`forebay.writer`); its dtype and shape are the column's kind
(`forebay.kinds.Kind(forebay.Codec.RAW, dtype=, shape=)`), which the tensor engine reads. Every file
must hold the listed keys with the same dtype and shape.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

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


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay import writer
    from forebay.kinds import Kind
    from forebay.options import Codec, DType

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dataset_dir")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument(
        "--keys", default=None, help="comma-separated tensor keys (default: all in the first file)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=64, help="rows per write batch")
    ap.add_argument(
        "--endpoint", default=None, help="object-store endpoint for an s3:// DATASET_DIR"
    )
    a = ap.parse_args(argv)
    files: list[str] = []
    for p in a.inputs:
        files += (
            sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".safetensors"))
            if os.path.isdir(p)
            else [p]
        )
    if a.seed >= 0:
        random.Random(a.seed).shuffle(files)
    keys = a.keys.split(",") if a.keys else None
    first = read_safetensors(files[0], keys)
    keys = keys or sorted(first)
    spec: dict[str, tuple[str, list[int]]] = {k: (first[k][0], list(first[k][1])) for k in keys}
    sch: dict[str, Any] = {"id": np.int64, "source": str, **{k: writer.Blob() for k in keys}}

    def batches() -> Iterator[dict[str, Any]]:
        for s in range(0, len(files), a.rows):
            chunk = files[s : s + a.rows]
            data = [read_safetensors(f, keys) for f in chunk]
            for f, d in zip(chunk, data):
                for k in keys:
                    if (d[k][0], list(d[k][1])) != spec[k]:
                        raise ValueError(f"{f}: {k} is {d[k][0]} {d[k][1]}, expected {spec[k]}")
            yield {
                "id": list(range(s, s + len(chunk))),
                "source": chunk,
                **{k: [d[k][2] for d in data] for k in keys},
            }

    kinds = {
        k: Kind(Codec.RAW, dtype=DType(spec[k][0]), shape=tuple(int(x) for x in spec[k][1]))
        for k in keys
    }
    writer.write(
        a.dataset_dir,
        sch,
        batches(),
        endpoint=a.endpoint,
        overwrite=True,
        builder="forebay.tools.ingest_tensors",
        kinds=kinds,
    )
    print(f"{len(files)} samples, tensors {spec} -> {a.dataset_dir}")


if __name__ == "__main__":
    main()
