"""Tar / zip shards and HTTP sources: 2,000 ImageNet val JPEGs packed as WebDataset tar shards
(key.jpg + key.cls) and a STORED zip, indexed zero-copy (forebay.index._shards); the image lane
over the shards == over the Lance copy (same bytes, same plan); the shards and a Lance dataset served
by a Range-capable HTTP server == local; the python stage reads shards; deflated zips are refused.
python bench/spec/check_shards.py LANCE_SORTED_URI SCRATCH_DIR"""
import io
import os
import shutil
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zipfile

import lance
import numpy as np
import torch
import forebay as fb

lance_uri, scratch = sys.argv[1], sys.argv[2]
N, B = 2000, 32
root = os.path.join(scratch, "shards")
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
t = lance.dataset(lance_uri).to_table(columns=["source", "label"], limit=N).to_pydict()
for k in range(4):
    with tarfile.open(os.path.join(root, f"shard-{k:03d}.tar"), "w") as tf:
        for i in range(k * N // 4, (k + 1) * N // 4):
            key = f"s{i:06d}"
            for ext, data in (("jpg", open(t["source"][i], "rb").read()), ("cls", str(t["label"][i]).encode())):
                ti = tarfile.TarInfo(f"{key}.{ext}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
print("manifest:", fb.index.shards(root, root))


def batches(uri, n=8, endpoint=None, **kw):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri, endpoint=endpoint), global_batch_size=B, shuffle=fb.Shuffle.NONE, seed=0), fb.Image()).transform(fb.Resize(146), fb.CenterCrop(128)).to_torch("cuda:0", **kw))
    out = []
    for i, (_, b) in enumerate(p.steps()):
        out.append((b["image"].cpu(), b["label"].cpu(), b["row"].tolist()))
        if i == n - 1:
            break
    return out


ref = batches(lance_uri)
sh = batches(root)
assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ref, sh)), "shards != lance"
print(f"tar shards: {len(sh) * B} images == Lance copy (pixels, labels)")


from _httpserve import serve  # noqa: E402


srv, url = serve(root)
hb = batches(url + "/")
assert all(torch.equal(a[0], b[0]) for a, b in zip(sh, hb)), "http shards != local"
print(f"http shards ({url}): == local")
srv2, url2 = serve(lance_uri)
hl = batches(url2 + "/")
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, hl)), "http lance != local"
print(f"http Lance dataset: == local")

sizes = []
for _, (_, b) in zip(range(3), fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=B, shuffle=fb.Shuffle.NONE), fb.Fields("label"), fb.Python(lambda s: {"n": len(s["image"]), "label": s["label"]}, columns=["image"])).steps()):
    sizes += b["n"].tolist()
assert sizes[:B] == [len(open(p, "rb").read()) for p in t["source"][:B]]
print("python stage over shards: bytes match")

zroot = os.path.join(scratch, "zipshards")
shutil.rmtree(zroot, ignore_errors=True)
os.makedirs(zroot)
with zipfile.ZipFile(os.path.join(zroot, "a.zip"), "w", zipfile.ZIP_STORED) as z:
    for i in range(N):
        z.writestr(f"s{i:06d}.jpg", open(t["source"][i], "rb").read())
        z.writestr(f"s{i:06d}.cls", str(t["label"][i]))
fb.index.shards(zroot, zroot, pattern="*.zip")
zb = batches(zroot)
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, zb)), "zip shards != lance"
print("stored zip: == Lance copy")
droot = os.path.join(scratch, "zip-deflated")
shutil.rmtree(droot, ignore_errors=True)
os.makedirs(droot)
with zipfile.ZipFile(os.path.join(droot, "b.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for i in range(N):
        z.writestr(f"s{i:06d}.jpg", open(t["source"][i], "rb").read())
        z.writestr(f"s{i:06d}.cls", str(t["label"][i]))
fb.index.shards(droot, droot, pattern="*.zip")  # deflated members: virtual objects, inflated on read
db = batches(droot)
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, db)), "deflated zip shards != lance"
print("deflated zip: == Lance copy (members inflated on read)")
# Remote shards: indexed with ranged header reads, read with ranged GETs.
srv3, url3 = serve(root)
os.makedirs(os.path.join(scratch, "httpman"), exist_ok=True)
fb.index.shards(os.path.join(scratch, "httpman"), url3 + "/", shard_paths=[f"{url3}/shard-{k:03d}.tar" for k in range(4)])
srv4, url4 = serve(os.path.join(scratch, "httpman"))  # the remote-built manifest, served apart
import filecmp  # noqa: E402

from forebay._manifest import read_rows  # noqa: E402

same = read_rows(os.path.join(scratch, "httpman", "_forebay")).equals(read_rows(os.path.join(root, "_forebay")))
print(f"http shards indexed remotely: rows.arrow identical to the local index: {same}")
assert same
srv3.shutdown()
srv4.shutdown()
if os.environ.get("AWS_ACCESS_KEY_ID"):
    import boto3

    s3 = boto3.client("s3", endpoint_url="http://localhost:9000")
    for k in range(4):
        s3.upload_file(os.path.join(root, f"shard-{k:03d}.tar"), "bench", f"check-shards/tar/shard-{k:03d}.tar")
    s3.upload_file(os.path.join(zroot, "a.zip"), "bench", "check-shards/zip/a.zip")
    ep = "http://localhost:9000"
    fb.index.shards("s3://bench/check-shards/tar", "s3://bench/check-shards/tar", endpoint=ep)
    fb.index.shards("s3://bench/check-shards/zip", "s3://bench/check-shards/zip", pattern="*.zip", endpoint=ep)
    for sub in ("tar", "zip"):
        rb = batches(f"s3://bench/check-shards/{sub}", endpoint=ep)
        assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, rb)), f"s3 {sub} != lance"
    print("s3 tar and zip shards, indexed on S3: == Lance copy")
    for o in s3.list_objects_v2(Bucket="bench", Prefix="check-shards/").get("Contents", []):
        s3.delete_object(Bucket="bench", Key=o["Key"])
srv.shutdown()
srv2.shutdown()
shutil.rmtree(root)
shutil.rmtree(zroot)
shutil.rmtree(os.path.join(scratch, "httpman"), ignore_errors=True)
print("ok")
