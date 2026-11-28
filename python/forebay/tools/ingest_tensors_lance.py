"""Build a forebay tensor dataset (Lance) from safetensors files.

E.g. cached VAE latents and text
embeddings, one file per sample, as musubi-tuner / finetrainers write them).

    python -m forebay.tools.ingest_tensors_lance OUT_URI FILE_OR_DIR... [--keys latent,text] [--seed 0]

Each tensor key becomes a packed blob column of its raw bytes (little endian, row-major); dtype and
shape are recorded in the dataset's schema metadata (`forebay.tensors`: JSON {key: [dtype, shape]}).
Every file must hold the listed keys with the same dtype and shape. Then build the manifest:

    forebay-manifest OUT_URI --out OUT_URI/_forebay --blob latent --blob text
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
from collections.abc import Iterator, Sequence

import pyarrow as pa

PACK_ALL = 1 << 40
DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "U8": "uint8", "I64": "int64"}


def read_safetensors(path: str, keys: Sequence[str] | None) -> dict[str, tuple[str, list[int], bytes]]:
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
    import lance
    import lance.blob
    from lance.blob import blob_array

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--keys", default=None, help="comma-separated tensor keys (default: all in the first file)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=64, help="rows per write batch")
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V")
    a = ap.parse_args(argv)
    files: list[str] = []
    for p in a.inputs:
        files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".safetensors")) if os.path.isdir(p) else [p]
    if a.seed >= 0:
        random.Random(a.seed).shuffle(files)
    keys = a.keys.split(",") if a.keys else None
    first = read_safetensors(files[0], keys)
    keys = keys or sorted(first)
    spec = {k: [first[k][0], first[k][1]] for k in keys}
    fields = [pa.field("id", pa.int64()), pa.field("source", pa.string())]
    fields += [lance.blob.blob_field(k, dedicated_size_threshold=PACK_ALL) for k in keys]
    sch = pa.schema(fields, metadata={"forebay.tensors": json.dumps(spec)})

    def batches() -> Iterator[pa.RecordBatch]:
        for s in range(0, len(files), a.rows):
            chunk = files[s:s + a.rows]
            data = [read_safetensors(f, keys) for f in chunk]
            for f, d in zip(chunk, data):
                for k in keys:
                    if [d[k][0], d[k][1]] != spec[k]:
                        raise ValueError(f"{f}: {k} is {d[k][0]} {d[k][1]}, expected {spec[k]}")
            yield pa.record_batch(
                [pa.array(range(s, s + len(chunk)), pa.int64()), pa.array(chunk)]
                + [blob_array([d[k][2] for d in data]) for k in keys], schema=sch)

    so = dict(kv.split("=", 1) for kv in a.storage_option)
    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), a.out, schema=sch, mode="overwrite",
                        storage_options=so or None)
    print(f"{len(files)} samples, tensors {spec} -> {a.out}")


if __name__ == "__main__":
    main()
