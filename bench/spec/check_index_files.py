"""forebay.index.files / forebay.index.table: a local glob and a path list over ImageNet val == the Lance copy
(pixels, labels from parent dirs); an http(s) URL list served by a Range server; an s3:// glob on
the local rustfs (needs AWS_* env). python bench/spec/check_index_files.py LANCE_SORTED FOLDER SCRATCH"""
import os
import shutil
import sys

import lance
import torch
import forebay as fb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
lance_uri, folder, scratch = sys.argv[1:4]
B, N = 32, 8


def batches(uri, n=N, **ds):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri, **ds), global_batch_size=B, shuffle=fb.Shuffle.NONE, seed=0), fb.Image(), fb.Fields("label")).transform(fb.Resize(146), fb.CenterCrop(128)).to_torch("cuda:0"))
    out = []
    for i, (_, b) in enumerate(p.steps()):
        out.append((b["image"].cpu(), b["label"].cpu()))
        if i == n - 1:
            break
    return out


ref = batches(lance_uri)
d1 = os.path.join(scratch, "glob")
shutil.rmtree(d1, ignore_errors=True)
os.makedirs(d1)
fb.index.files(d1, f"{folder}/**/*.jpg", fields_from_path=fb.index.PARENT)
g = batches(d1)
assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ref, g)), "glob != lance"
print(f"local glob: {N * B} images == Lance copy (pixels, parent-dir labels)")
src = lance.dataset(lance_uri).to_table(columns=["source"], limit=N * B * 2).column("source").to_pylist()
d2 = os.path.join(scratch, "list")
shutil.rmtree(d2, ignore_errors=True)
os.makedirs(d2)
open(os.path.join(d2, "paths.txt"), "w").write("\n".join(src) + "\n")
fb.index.files(d2, os.path.join(d2, "paths.txt"), fields_from_path=fb.index.PARENT)
l2 = batches(d2)
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, l2)), "path list != lance"
print("path list (.txt): == Lance copy")

from _httpserve import serve  # noqa: E402  (a Range-capable test server)

srv, url = serve("/")
d3 = os.path.join(scratch, "http")
shutil.rmtree(d3, ignore_errors=True)
os.makedirs(d3)
fb.index.files(d3, [url + p for p in src], fields_from_path=fb.index.PARENT, root_dir=url + "/")
# Serve the manifest next to the files: a directory tree at / with _forebay at the URL root is not
# writable here, so point a second server at a tree that has both (symlinks).
tree = os.path.join(scratch, "httptree")
shutil.rmtree(tree, ignore_errors=True)
os.makedirs(tree)
os.symlink(os.path.join(d3, "_forebay"), os.path.join(tree, "_forebay"))
os.symlink("/home", os.path.join(tree, "home"))
srv2, url2 = serve(tree)
h = batches(url2 + "/")
assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, h)), "http list != lance"
print("http URL list: == Lance copy")
srv.shutdown()
srv2.shutdown()
if os.environ.get("AWS_ACCESS_KEY_ID"):
    import boto3

    s3 = boto3.client("s3", endpoint_url="http://localhost:9000")
    for p in src[:N * B]:
        rel = p.split("/folder/", 1)[1]
        s3.upload_file(p, "bench", f"check-files/{rel}")
    fb.index.files("s3://bench/check-files", "s3://bench/check-files/**/*.jpg", fields_from_path=fb.index.PARENT,
                endpoint="http://localhost:9000")
    s = batches("s3://bench/check-files", endpoint="http://localhost:9000")
    assert all(torch.equal(a[0], b[0]) for a, b in zip(ref, s)), "s3 glob != lance"
    print("s3 glob (rustfs): == Lance copy")
    for o in s3.list_objects_v2(Bucket="bench", Prefix="check-files/").get("Contents", []):
        s3.delete_object(Bucket="bench", Key=o["Key"])
for d in (d1, d2, d3, tree):
    shutil.rmtree(d, ignore_errors=True)
print("ok")
