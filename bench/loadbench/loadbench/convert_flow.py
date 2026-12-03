"""MPI-Sintel training pairs -> forebay tensor dataset (Lance): img1, img2 uint8 [H,W,3], flow float32
[H,W,2] as raw blob columns (forebay.tools.ingest_tensors layout), rows in a seeded random order.

    python -m loadbench.convert_flow SINTEL_ROOT OUT_URI   (then indexes it: forebay.lance.index)
"""
import json
import random
import sys

import numpy as np
import pyarrow as pa
from PIL import Image

from loadbench.loaders.flow import read_flo, sintel_pairs


def main():
    import lance
    import lance.blob
    from lance.blob import blob_array

    root, out = sys.argv[1:3]
    pairs = sintel_pairs(root)
    random.Random(0).shuffle(pairs)
    a, b, f = pairs[0]
    h, w = np.array(Image.open(a)).shape[:2]
    spec = {"img1": ["uint8", [h, w, 3]], "img2": ["uint8", [h, w, 3]], "flow": ["float32", [h, w, 2]]}
    big = 1 << 40
    sch = pa.schema([pa.field("id", pa.int64()), pa.field("source", pa.string())]
                    + [lance.blob.blob_field(k, dedicated_size_threshold=big) for k in spec],
                    metadata={"forebay.tensors": json.dumps(spec)})

    def batches(n=32):
        for s in range(0, len(pairs), n):
            chunk = pairs[s:s + n]
            cols = {k: [] for k in spec}
            for a, b, f in chunk:
                cols["img1"].append(np.ascontiguousarray(np.array(Image.open(a))[..., :3]).tobytes())
                cols["img2"].append(np.ascontiguousarray(np.array(Image.open(b))[..., :3]).tobytes())
                cols["flow"].append(np.ascontiguousarray(read_flo(f), dtype="<f4").tobytes())
            yield pa.record_batch([pa.array(range(s, s + len(chunk)), pa.int64()), pa.array([c[0] for c in chunk])]
                                  + [blob_array(cols[k]) for k in spec], schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch, mode="overwrite")
    import forebay.lance

    forebay.lance.index(out, blobs=["img1", "img2", "flow"])
    print(f"{len(pairs)} pairs {spec} -> {out}")


if __name__ == "__main__":
    main()
