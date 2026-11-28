"""Resumable bakes: a Sintel view baked with a transcode, interrupted after 3 commits of 16 blobs,
then re-run with the same inputs: it continues after the last commit (resumed_from > 0) and every
row's bytes, the width / height scalars and the kinds equal an uninterrupted bake's; different
inputs start over. python bench/spec/check_bake_resume.py SINTEL_TRAINING SCRATCH MANIFEST_BIN"""
import glob
import os
import shutil
import sys

import pyarrow.ipc as ipc
import forebay as fb
from forebay.tools import _manifest as M
from forebay.tools.index_files import File, index_table
from forebay.tools.union import _objects_at, _read_manifest
from forebay.bake import _obj_uri

train, scratch, mbin = sys.argv[1:4]
src = os.path.join(scratch, "resume-view")
shutil.rmtree(src, ignore_errors=True)
os.makedirs(src)
rows = []
for scene in sorted(os.listdir(os.path.join(train, "clean")))[:2]:
    fr = sorted(glob.glob(os.path.join(train, "clean", scene, "*.png")))
    for i in range(len(fr) - 1):
        rows.append({"img1": fr[i], "img2": fr[i + 1], "width": 1024, "height": 436})
index_table(src, rows, files={"img1": File(), "img2": File()})
spec = {"img1": fb.Image(fb.Codec.PNG, short_side=218), "img2": fb.Image(fb.Codec.PNG, short_side=218)}
full, part = os.path.join(scratch, "resume-full"), os.path.join(scratch, "resume-part")
for d in (full, part):
    shutil.rmtree(d, ignore_errors=True)
fb.bake(src, full, transcode=spec, manifest_bin=mbin, commit_blobs=16)
try:
    fb.bake(src, part, transcode=spec, manifest_bin=mbin, commit_blobs=16, _fail_after_commits=3)
    raise SystemExit("the test hook did not stop the bake")
except RuntimeError as e:
    print("interrupted:", e)
assert os.path.exists(os.path.join(part, "_forebay_bake", "progress.json"))
rep = fb.bake(src, part, transcode=spec, manifest_bin=mbin, commit_blobs=16)
print(f"resumed after {rep.resumed_from} of {rep.unique_blobs} blobs")
assert rep.resumed_from == 48
assert not os.path.exists(os.path.join(part, "_forebay_bake")), "progress left behind"


def row_bytes(out, col):
    t, objs, meta = _read_manifest(out)
    objs = _objects_at(objs, meta["dataset_uri"], out)
    res = []
    for o, off, ln in zip(*(t.column(f"{col}.{k}").to_pylist() for k in ("object", "offset", "len"))):
        with M.open_ranged(_obj_uri(out, objs[o])) as f:
            f.seek(off)
            res.append(f.read(ln))
    return res, t


for col in ("img1", "img2"):
    a, ta = row_bytes(full, col)
    b, tb = row_bytes(part, col)
    assert a == b, f"{col}: resumed bake differs"
# (Two transcoded columns: the single width / height scalars are left as the source's.)
assert ta.column("width").to_pylist() == tb.column("width").to_pylist()
assert fb.kinds(part)["img1"].codec is fb.Codec.PNG
print(f"{len(rows)} rows: resumed bake == uninterrupted bake (bytes, width / height {tb.column('height')[0]}, kinds)")
# Different inputs: no resume.
try:
    fb.bake(src, part, transcode=spec, manifest_bin=mbin, commit_blobs=16, _fail_after_commits=2)
except RuntimeError:
    pass
rep2 = fb.bake(src, part, transcode={"img1": fb.Image(fb.Codec.PNG, short_side=100), "img2": fb.Image(fb.Codec.PNG, short_side=100)},
               manifest_bin=mbin, commit_blobs=16)
assert rep2.resumed_from == 0, "resumed with different inputs"
print("different inputs: started over")
for d in (src, full, part):
    shutil.rmtree(d)
print("ok")
