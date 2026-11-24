"""Tar / zip shards and HTTP sources: 2,000 ImageNet val JPEGs packed as WebDataset tar shards
(key.jpg + key.cls) and a STORED zip, indexed zero-copy (forebay.tools.index_shards); the image lane
over the shards == over the Lance copy (same bytes, same plan); the shards and a Lance dataset served
by a Range-capable HTTP server == local; the python stage reads shards; deflated zips are refused.
python bench/spec/check_shards.py LANCE_SORTED_URI SCRATCH_DIR"""
import http.server
import io
import os
import re
import shutil
import sys
import tarfile
import threading
import zipfile

import lance
import numpy as np
import torch
import forebay as fb
from forebay.tools.index_shards import index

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
print("manifest:", index(root))


def batches(uri, n=8, **kw):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=B, shuffle="none", seed=0))
         .image(128, crop="center", crop_resize=146).to_torch("cuda:0", **kw))
    out = []
    for i, (_, b) in enumerate(p):
        out.append((b["image"].cpu(), b["label"].cpu(), list(b["row"])))
        if i == n - 1:
            break
    return out


ref = batches(lance_uri)
sh = batches(root)
assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ref, sh)), "shards != lance"
print(f"tar shards: {len(sh) * B} images == Lance copy (pixels, labels)")


class Range(http.server.SimpleHTTPRequestHandler):
    """Static files with byte ranges (http.server ignores Range)."""

    def log_message(self, *a):
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):  # the client stopped reading early
            pass

    def do_GET(self):
        m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = self.translate_path(self.path)
        if not m or not os.path.isfile(path):
            return super().do_GET()
        size = os.path.getsize(path)
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else size - 1
        b = min(b, size - 1)
        with open(path, "rb") as f:
            f.seek(a)
            data = f.read(b - a + 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(data)


def serve(directory):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: Range(*a, directory=directory))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


srv, url = serve(root)
hb = batches(url + "/")
assert all(torch.equal(a[0], b[0]) for a, b in zip(sh, hb)), "http shards != local"
print(f"http shards ({url}): == local")
srv2, url2 = serve(lance_uri)
hl = batches(url2 + "/")
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, hl)), "http lance != local"
print(f"http Lance dataset: == local")

sizes = []
for _, (_, b) in zip(range(3), fb.Pipeline(fb.Plan(fb.Dataset(root), batch=B, shuffle="none"))
                .fields("label").python(lambda s: {"n": len(s["image"]), "label": s["label"]}, columns=["image"])):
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
index(zroot, "*.zip")
zb = batches(zroot)
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, zb)), "zip shards != lance"
print("stored zip: == Lance copy")
with zipfile.ZipFile(os.path.join(zroot, "b.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("x.jpg", b"0" * 100)
try:
    index(zroot, "b.zip")
    raise AssertionError("deflated zip accepted")
except ValueError as e:
    print("deflated zip refused:", str(e)[:70])
srv.shutdown()
srv2.shutdown()
shutil.rmtree(root)
shutil.rmtree(zroot)
print("ok")
