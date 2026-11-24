"""Images/s and GETs from S3 for a shuffle with and without merging across batches.
python bench/images/s3_merge.py URI SHUFFLE MERGE [BATCHES]"""
import sys, time
import torch
from forebay import _forebay as fb

uri, shuffle, merge = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 120
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}
lane = fb.ImageLane(uri, 256, shuffle=shuffle, threads=10, merge_batches=merge, lookahead=4, io_limit=16, **kw)
for _ in range(5):
    lane.next()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(n):
    lane.next()
torch.cuda.synchronize()
dt = time.perf_counter() - t
io = lane.io_stats()
print(f"{uri.split('/')[0] or 'local'} {shuffle} merge={merge or 'auto'}: {n * 256 / dt:.0f} img/s; {io.split(', limit')[0]}; "
      f"{io.split('ttfb ')[1].split(', retries')[0]}")
