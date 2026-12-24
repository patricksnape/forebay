"""TFRecord (tf.Example) and JSONL indexed in place: 2,000 ImageNet val JPEGs written as TFRecords
(image/encoded, image/class/label, a 16-float embedding, a caption) by a minimal writer (no
TensorFlow); the image lane over them == the Lance copy; the tensor lane returns the embeddings;
whole records + fb.Python(); JSONL lines with parsed fields.
python bench/spec/check_records.py LANCE_SORTED SCRATCH"""
import json
import os
import shutil
import struct
import sys

import lance
import numpy as np
import torch
import forebay as fb
from forebay.index._records import parse_example

lance_uri, scratch = sys.argv[1], sys.argv[2]
N, B = 2000, 32
root = os.path.join(scratch, "tfrecords")
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)

_T = []
for i in range(256):
    c = i
    for _ in range(8):
        c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
    _T.append(c)


def crc32c(b):
    c = 0xFFFFFFFF
    for x in b:
        c = _T[(c ^ x) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def masked(b):
    c = crc32c(b)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def varint(v):
    out = bytearray()
    v &= (1 << 64) - 1
    while True:
        out.append((v & 0x7F) | (0x80 if v > 0x7F else 0))
        v >>= 7
        if not v:
            return bytes(out)


def field(num, payload):  # length-delimited
    return varint(num << 3 | 2) + varint(len(payload)) + payload


def example(feats):
    entries = b""
    for k, (kind, v) in feats.items():
        if kind == "bytes":
            f = field(1, b"".join(field(1, x) for x in v))
        elif kind == "float":
            f = field(2, field(1, struct.pack(f"<{len(v)}f", *v)))
        else:
            f = field(3, field(1, b"".join(varint(x) for x in v)))
        entries += field(1, field(1, k.encode()) + field(2, f))
    return field(1, entries)


t = lance.dataset(lance_uri).to_table(columns=["source", "label"], limit=N).to_pydict()
emb = np.random.default_rng(0).standard_normal((N, 16)).astype(np.float32)
for k in range(3):
    with open(os.path.join(root, f"train-{k:03d}.tfrecord"), "wb") as f:
        for i in range(k * N // 3, (k + 1) * N // 3 if k < 2 else N):
            ex = example({"image/encoded": ("bytes", [open(t["source"][i], "rb").read()]),
                          "image/class/label": ("int64", [t["label"][i]]),
                          "embedding": ("float", emb[i].tolist()),
                          "caption": ("bytes", [f"image {i}".encode()])})
            hdr = struct.pack("<Q", len(ex))
            # Data CRCs are left 0 (forebay does not check them; pure-Python CRC32C over ~120 MB of
            # JPEGs is minutes): readers that verify CRCs would reject these files.
            f.write(hdr + struct.pack("<I", masked(hdr)) + ex + struct.pack("<I", 0))
fb.index.tfrecord(root, f"{root}/*.tfrecord", features={
    "image/encoded": fb.index.Bytes("image"), "image/class/label": fb.index.Int("label"),
    "embedding": fb.index.FloatList("emb", shape=(16,)), "caption": fb.index.Str("caption")})


def take(p, n):
    out = []
    for i, (_, b) in enumerate(p.steps()):
        # Keep copies: a lane hands out at most max_batches_out buffers at once.
        out.append({k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()})
        if i == n - 1:
            break
    return out


def images(uri):
    return take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, shuffle=fb.Shuffle.NONE), fb.Image(), fb.Fields("label")).transform(fb.Resize(146), fb.CenterCrop(128)).to_torch("cuda:0"), 8)


ref, rec = images(lance_uri), images(root)
assert all(torch.equal(a["image"], b["image"]) and torch.equal(a["label"], b["label"]) for a, b in zip(ref, rec))
print("TFRecord image/encoded + label: == Lance copy (pixels, labels)")
eb = take(fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=B, shuffle=fb.Shuffle.NONE), fb.Tensor("emb", dtype=fb.DType.FLOAT32, shape=(16,)))
          .to_torch("cuda:0"), 4)
got = torch.cat([b["emb"].float().cpu() for b in eb]).numpy()
assert np.array_equal(got, emb[:len(got)]), "embeddings differ"
attrs = fb.attributes(fb.Dataset(root))
print(f"embedding (packed float list) via the tensor lane: exact; attributes {sorted(attrs.keys())}")

whole = os.path.join(scratch, "tfrecords-whole")
shutil.rmtree(whole, ignore_errors=True)
os.makedirs(whole)
for k in range(3):
    os.symlink(os.path.join(root, f"train-{k:03d}.tfrecord"), os.path.join(whole, f"train-{k:03d}.tfrecord"))
fb.index.tfrecord(whole, f"{whole}/*.tfrecord")


def labels_of(sample):
    rec = bytes(sample["record"])
    ex = parse_example(rec)
    return {"label": ex["image/class/label"][1][0]}


lb = take(fb.Pipeline(fb.Plan(fb.Dataset(whole), global_batch_size=B, shuffle=fb.Shuffle.NONE), fb.Python(labels_of)), 2)
assert lb[0]["label"].tolist() == t["label"][:B]
print("whole records + fb.Python(parse_example): labels match")

jl = os.path.join(scratch, "jsonl")
shutil.rmtree(jl, ignore_errors=True)
os.makedirs(jl)
with open(os.path.join(jl, "a.jsonl"), "w") as f:
    for i in range(500):
        f.write(json.dumps({"caption": f"caption {i}", "id": i, "label": i % 7}) + "\n")
fb.index.lines(jl, f"{jl}/*.jsonl", fields=["id", "label"])
lines = take(fb.Pipeline(fb.Plan(fb.Dataset(jl), global_batch_size=B, shuffle=fb.Shuffle.NONE), fb.Python(lambda s: {"caption": json.loads(bytes(s["line"]))["caption"]})), 2)
assert lines[0]["caption"][3] == "caption 3"
a = fb.attributes(fb.Dataset(jl))
assert a["label"][:3].tolist() == [0, 1, 2] or a.kinds["label"] is fb.options.AttrKind.CATEGORY
print("JSONL: line blobs + parsed fields as attributes", {k: a.kinds[k] for k in a.keys()})
for d in (root, whole, jl):
    shutil.rmtree(d)
print("ok")
