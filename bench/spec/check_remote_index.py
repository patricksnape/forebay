"""Indexing remote shards reads headers, not the shards: a tar of 20 x 3 MB members (and labels)
served over HTTP (Range) is indexed by index_shards from its URL with a few small ranged requests
(< 5% of its bytes), and the manifest's offsets point at the members' bytes; a tar of many small
members is read in 1 MiB blocks (not one request per member).
python bench/spec/check_remote_index.py SCRATCH"""
import io
from forebay.tools._manifest import read_rows as _read_rows
import os
import shutil
import sys
import tarfile

import pyarrow.ipc as ipc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _httpserve import serve  # noqa: E402

from forebay.tools import _manifest as M  # noqa: E402
import forebay as fb  # noqa: E402

scratch = sys.argv[1]
for name, n, size in (("big", 20, 3 << 20), ("small", 2000, 3000)):
    d = os.path.join(scratch, f"remote-{name}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    data = {}
    with tarfile.open(os.path.join(d, "a.tar"), "w") as tf:
        for i in range(n):
            b = os.urandom(size)
            for ext, x in (("jpg", b), ("cls", str(i % 7).encode())):
                ti = tarfile.TarInfo(f"s/k{i:05d}.{ext}")
                ti.size = len(x)
                tf.addfile(ti, io.BytesIO(x))
            data[f"s/k{i:05d}"] = b
    total = os.path.getsize(os.path.join(d, "a.tar"))
    srv, url = serve(d)
    out = os.path.join(scratch, f"remote-{name}-manifest")
    shutil.rmtree(out, ignore_errors=True)
    M.RANGED_STATS.update(requests=0, bytes=0)
    fb.index.shards(url, shard_paths=[f"{url}/a.tar"], manifest_dir=out)
    req, got = M.RANGED_STATS["requests"], M.RANGED_STATS["bytes"]
    srv.shutdown()
    rows = _read_rows(os.path.join(out, "_forebay")).to_pydict()
    with open(os.path.join(d, "a.tar"), "rb") as f:
        for k, off, ln in zip(rows["source"], rows["image.offset"], rows["image.len"]):
            f.seek(off)
            assert f.read(ln) == data[k], f"{k}: manifest offset wrong"
    assert rows["label"] == [i % 7 for i in range(n)]
    print(f"{name}: {n} members, tar {total / 2**20:.1f} MiB: {req} ranged requests, {got / 2**20:.2f} MiB fetched "
          f"({100 * got / total:.1f}%); offsets and labels correct")
    if name == "big":
        assert got < 0.05 * total, "fetched too much of a large-member tar"
    else:
        assert req <= total / (1 << 20) + 4, "one request per small member"
    shutil.rmtree(d)
    shutil.rmtree(out)
print("ok")
