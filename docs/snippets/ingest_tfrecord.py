import os
import struct
from typing import Any

import numpy as np

import forebay


def varint(n: int) -> bytes:
    """Encode `n` as a protobuf varint."""
    out = b""
    while True:
        b, n = n & 0x7F, n >> 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def field(num: int, payload: bytes) -> bytes:
    """Encode a length-delimited protobuf field."""
    return varint(num << 3 | 2) + varint(len(payload)) + payload


def example(feats: dict[str, tuple[str, Any]]) -> bytes:
    """Encode a tf.Example from {key: (kind, value)} by hand, without
    TensorFlow."""
    entries = b""
    for key, (kind, v) in feats.items():
        if kind == "bytes":
            feat = field(1, field(1, v))
        elif kind == "int64":
            feat = field(3, field(1, varint(v)))
        else:
            feat = field(2, field(1, np.asarray(v, np.float32).tobytes()))
        entries += field(1, field(1, key.encode()) + field(2, feat))
    return field(1, entries)


os.makedirs("data/ing_tfr", exist_ok=True)
with open("data/ing_tfr/train-0.tfrecord", "wb") as f:
    for i in range(6):
        rec = example(
            {
                "image/encoded": ("bytes", bytes([i]) * 20),
                "image/class/label": ("int64", i % 3),
                "embedding": ("float", np.full(4, i)),
            }
        )
        # A TFRecord frame: [length][crc][data][crc].
        f.write(struct.pack("<Q", len(rec)) + b"\0" * 4 + rec + b"\0" * 4)

forebay.index.tfrecord(
    "data/ing_tfr_ds",
    "data/ing_tfr/*.tfrecord",
    features={
        # a blob inside the record
        "image/encoded": forebay.index.Bytes("image"),
        "image/class/label": forebay.index.Int("label"),  # a scalar column
        # packed floats: a tensor blob
        "embedding": forebay.index.FloatList("emb", shape=(4,)),
    },
)
ds = forebay.Dataset("data/ing_tfr_ds")
print(
    sorted(forebay.attributes(ds).keys()), forebay.attributes(ds).rows, "rows"
)
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            ds, global_batch_size=6, seed=0, shuffle=forebay.Shuffle.NONE
        )
    )
    .tensor("emb", forebay.DType.FLOAT32, (4,))
    .fields("label")
    .to_torch("cuda:0")
)
for step, batch in pipe:
    print(batch["emb"][:, 0].tolist(), batch["label"].tolist())
    break
