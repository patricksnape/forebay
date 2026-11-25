"""Compressed manifests cost no steady-state throughput: (1) size of a 10M-row manifest (one blob
column + label + caption) uncompressed vs zstd; (2) open time on the Rust side, first open
(decompress into the node cache) vs later opens (mmap the cached copy) vs an uncompressed manifest;
(3) the text stage's per-batch cost (take 256 random rows from 10M captions); (4) image-lane
throughput with the old (uncompressed) and the new (compressed) manifest of the same dataset.
python bench/spec/check_manifest_compression.py IMAGE_LANCE SCRATCH"""
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

import forebay as fb
from forebay.tools import _manifest as M

uri, scratch = sys.argv[1:3]
N = 10_000_000
d = os.path.join(scratch, "manifest-10m")
shutil.rmtree(d, ignore_errors=True)
os.makedirs(d)
rng = np.random.default_rng(0)
ln = rng.integers(20_000, 200_000, N).astype(np.uint32)
off = np.concatenate([[0], np.cumsum(ln[:-1], dtype=np.uint64)]).astype(np.uint64)
obj = (np.arange(N) // 10_000).astype(np.uint32)
caps = pa.array([f"a photo of thing {i} near {i % 977} with {i % 31} others" for i in range(N)])
M.write_manifest(d, {"image": (obj, off, ln)}, {"label": rng.integers(0, 1000, N).astype(np.int64), "caption": caps},
                 [f"part-{i:05d}.bin" for i in range(N // 10_000)], "bench", out=os.path.join(d, "_forebay"))
mf = os.path.join(d, "_forebay")
raw = pa.Table.from_pydict({"image.object": obj, "image.offset": off, "image.len": ln})
size = lambda p: os.path.getsize(p) / 1e6  # noqa: E731
print(f"10M rows: rows.arrow {size(mf + '/rows.arrow'):.0f} MB (uncompressed locations {raw.nbytes / 1e6:.0f} MB + label), "
      f"text.arrow {size(mf + '/text.arrow'):.0f} MB (captions raw {caps.nbytes / 1e6:.0f} MB)")

# (2) Rust open: a planner over the manifest opens it (forebay-manifest decode + cache).
cache = os.path.join(scratch, "manifest-cache")
shutil.rmtree(cache, ignore_errors=True)
code = f"""
import time, forebay._forebay as f
t = time.perf_counter(); f.manifest_open({mf!r}, {cache!r}); print(time.perf_counter() - t)
"""
py = sys.executable
first = float(subprocess.run([py, "-c", code], capture_output=True, text=True).stdout.split()[-1])
again = float(subprocess.run([py, "-c", code], capture_output=True, text=True).stdout.split()[-1])
# Uncompressed copy of the same manifest for reference.
u = os.path.join(d, "_forebay_u")
shutil.copytree(mf, u)
t = ipc.open_file(pa.memory_map(mf + "/rows.arrow")).read_all()
with ipc.new_file(u + "/rows.arrow", t.schema) as w:
    for b in t.to_batches(max_chunksize=65536):
        w.write_batch(b)
code_u = code.replace(repr(mf), repr(u))
plain = float(subprocess.run([py, "-c", code_u], capture_output=True, text=True).stdout.split()[-1])
print(f"open (Rust): first {first * 1e3:.0f} ms (decompress to node cache), later {again * 1e3:.0f} ms, "
      f"uncompressed manifest {plain * 1e3:.0f} ms")

# (3) text stage per batch.
from forebay.text import StringColumn, column_array  # noqa: E402

t0 = time.perf_counter()
col = column_array(fb.Dataset(d), "caption", cache_dir=os.path.join(scratch, "text-cache"))
t_first = time.perf_counter() - t0
t0 = time.perf_counter()
col = column_array(fb.Dataset(d), "caption", cache_dir=os.path.join(scratch, "text-cache"))
t_again = time.perf_counter() - t0
sc = StringColumn(col)
ts = []
for _ in range(200):
    rows = rng.integers(0, N, 256)
    t0 = time.perf_counter()
    got = sc.take(rows)
    ts.append(time.perf_counter() - t0)
assert got == col.take(pa.array(rows)).to_pylist(), "StringColumn.take differs from Arrow take"
print(f"text column: first load {t_first:.2f} s (decompress once per node), later {t_again * 1e3:.0f} ms (mmap); "
      f"per batch of 256: {np.median(ts) * 1e6:.0f} us median")
shutil.rmtree(d)

# (4) lane throughput: the same images with the original (uncompressed) and a rebuilt (compressed)
# manifest. A hard-linked copy of the Lance dataset; its _forebay is removed first (rebuilding in
# place would truncate the original's files through the shared inodes).
import torch  # noqa: E402

z = os.path.join(scratch, "manifest-z-copy")
shutil.rmtree(z, ignore_errors=True)
subprocess.run(["cp", "-al", uri, z], check=True)
shutil.rmtree(os.path.join(z, "_forebay"))
cols = [c for c in ("label", "width", "height") if c in fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=1)).image().attributes()]
subprocess.run(["forebay-manifest", z, "--out", z + "/_forebay", "--blob", "image",
                *[x for c in cols for x in ("--column", c)]], check=True, capture_output=True)
print(f"manifest rows.arrow: original {size(uri + '/_forebay/rows.arrow'):.2f} MB, compressed {size(z + '/_forebay/rows.arrow'):.2f} MB")


def rate(u, batches=150):
    p = fb.Pipeline(fb.Plan(fb.Dataset(u), batch=256, seed=0)).image(size=224).to_torch("cuda:0")
    it = iter(p)
    for i, (_, b) in enumerate(it):
        if i == 10:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        if i == 10 + batches:
            break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    it.close()
    return batches * 256 / dt


rate(uri), rate(z)  # warm
ra, rb = [], []
for _ in range(4):  # alternate: drift and noise hit both alike
    ra.append(rate(uri))
    rb.append(rate(z))
a, b2 = np.median(ra), np.median(rb)
print(f"image lane: original manifest {a:.0f} img/s {np.round(ra)}, compressed {b2:.0f} img/s {np.round(rb)} "
      f"({100 * (b2 / a - 1):+.1f}% median)")
shutil.rmtree(z)
print("ok")
