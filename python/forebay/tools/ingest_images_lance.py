"""Build a forebay image dataset (Lance) from an ImageFolder tree (one directory per class).

    python -m forebay.tools.ingest_images_lance OUT_URI ROOT [--seed 0] [--storage-option k=v ...]

Each row keeps the original JPEG bytes verbatim in a packed blob column (`image`; never one object per
image) plus `label` (class index, sorted directory names), `width`, `height` and `source`. Rows are
written in a seeded random order (as shard converters do) so runs of adjacent rows mix classes; pass
--seed -1 to keep directory order. Then build the manifest:

    forebay-manifest OUT_URI --out OUT_URI/_forebay --blob image --column label
"""

from __future__ import annotations

import argparse
import os
import random
import struct
from collections.abc import Iterator, Sequence

import pyarrow as pa

PACK_ALL = 1 << 40  # dedicated_size_threshold: keep every payload in packed .blob files


def jpeg_size(b: bytes) -> tuple[int, int]:
    """(width, height) from a JPEG's SOF marker (0, 0 if not found)."""
    i = 2
    while i + 9 < len(b):
        if b[i] != 0xFF:
            i += 1
            continue
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    return 0, 0


def schema() -> pa.Schema:
    import lance.blob

    return pa.schema([
        pa.field("id", pa.int64()),
        pa.field("source", pa.string()),
        lance.blob.blob_field("image", dedicated_size_threshold=PACK_ALL),
        pa.field("label", pa.int32()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
    ])


def batches(items: Sequence[tuple[int, str, int]], rows: int = 1024) -> Iterator[pa.RecordBatch]:
    from lance.blob import blob_array

    sch = schema()
    for s in range(0, len(items), rows):
        chunk = items[s:s + rows]
        data = [open(p, "rb").read() for _, p, _ in chunk]
        wh = [jpeg_size(d) for d in data]
        yield pa.record_batch([
            pa.array([i for i, _, _ in chunk], pa.int64()),
            pa.array([p for _, p, _ in chunk]),
            blob_array(data),
            pa.array([y for _, _, y in chunk], pa.int32()),
            pa.array([w for w, _ in wh], pa.int32()),
            pa.array([h for _, h in wh], pa.int32()),
        ], schema=sch)


def main(argv: Sequence[str] | None = None) -> None:
    import lance

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("root")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V")
    ap.add_argument("--rows-per-file", type=int, default=None, help="rows per Lance fragment")
    a = ap.parse_args(argv)
    classes = sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d)))
    files = [(os.path.join(a.root, c, f), y) for y, c in enumerate(classes)
             for f in sorted(os.listdir(os.path.join(a.root, c)))]
    if a.seed >= 0:
        random.Random(a.seed).shuffle(files)
    items = [(i, p, y) for i, (p, y) in enumerate(files)]
    so = dict(kv.split("=", 1) for kv in a.storage_option)
    sch = schema()
    kw = {"max_rows_per_file": a.rows_per_file} if a.rows_per_file else {}
    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches(items)), a.out, schema=sch,
                        mode="overwrite", storage_options=so or None, **kw)
    print(f"{len(items)} images, {len(classes)} classes -> {a.out}")


if __name__ == "__main__":
    main()
