"""Prime v2: image transcodes (downscale + JPEG / PNG / FBZC) with verify=, and a primed dataset to S3.
python bench/spec/check_bake_v2.py SINTEL_TRAINING SCRATCH MANIFEST_BIN [S3_ENDPOINT]
(S3: credentials from the environment; writes s3://bench/check-bake-v2 and deletes it after.)"""
import glob
import os
import shutil
import sys

import cv2
import numpy as np
import torch
import forebay as fb

train, scratch, mbin = sys.argv[1:4]
endpoint = sys.argv[4] if len(sys.argv) > 4 else None
src = os.path.join(scratch, "v2-view")
shutil.rmtree(src, ignore_errors=True)
os.makedirs(src)
rows = []
for scene in sorted(os.listdir(os.path.join(train, "clean")))[:3]:
    for f in sorted(glob.glob(os.path.join(train, "clean", scene, "*.png")))[:-1]:
        rows.append({"img": f, "scene": scene, "width": 1024, "height": 436,
                     "flow": os.path.join(train, "flow", scene, os.path.basename(f)[:-4] + ".flo")})
fb.index.table(src, rows, files={"img": fb.index.File(),
                              "flow": fb.index.File(offset=12, kind=fb.Kind(fb.Codec.RAW, fb.Role.VECTOR_FIELD, fb.DType.FLOAT32, (436, 1024, 2)))})


def take(uri, size, fmt=fb.ImageFormat.AUTO, n=3, endpoint=None):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri, endpoint=endpoint) if endpoint else fb.Dataset(uri), batch=4, seed=0,
                             shuffle=fb.Shuffle.NONE))
         .image(column="img", size=size, crop=fb.Crop.NONE, dct_scaling=False, format=fmt)
         .tensor("flow", fb.DType.FLOAT32, (436, 1024, 2)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8), image=fb.tuning.Image(staging_mb=96))))
    out = []
    for i, (_, b) in enumerate(p):
        out.append({k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()})
        if i == n - 1:
            break
    return out


cases = {"jpeg-218": fb.Image(fb.Codec.JPEG, short_side=218, quality=92), "png-218": fb.Image(fb.Codec.PNG, short_side=218),
         "fbzc-full": fb.Image(fb.Codec.FBZC)}
for name, spec in cases.items():
    out = os.path.join(scratch, "v2-" + name)
    rep = fb.prime(src, out, transcode={"img": spec}, manifest_bin=mbin, verify=12)
    print(name, rep.text().replace("\n", " | "))
    assert all(v["ok"] for v in rep.verify.values()), rep.verify
    assert rep.verify["flow"]["mode"] == "bytes"
    a = fb.attributes(fb.Dataset(out))
    h, w = (218, 512) if "218" in name else (436, 1024)
    assert set(a["width"].tolist()) == {w} and set(a["height"].tolist()) == {h}, "width / height scalars"
    k = fb.kinds(out)["img"]
    assert k.codec is spec.codec and k.role is fb.Role.IMAGE
    got = take(out, (h, w), fb.ImageFormat.FBZC if name.startswith("fbzc") else fb.ImageFormat.AUTO)
    for b in got:
        for j, r in enumerate(b["row"]):
            ref = cv2.imread(rows[r]["img"], cv2.IMREAD_COLOR)[..., ::-1]
            if h != 436:
                ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
            x = b["img"][j].permute(1, 2, 0).cpu().numpy()
            if name.startswith(("png", "fbzc")):
                assert np.array_equal(x, ref), name
            else:
                assert 10 * np.log10(255 ** 2 / np.mean((x.astype(float) - ref) ** 2)) > 35, name
            fl = np.fromfile(rows[r]["flow"], np.float32, offset=12).reshape(436, 1024, 2)
            assert np.array_equal(b["flow"][j].cpu().numpy(), fl)
    print(f"  lane batches == source ({'exact' if not name.startswith('jpeg') else 'PSNR > 35 dB'}), flow exact; "
          f"{rep.out_bytes / rep.unique_bytes:.2f}x bytes")
    if name != "png-218":
        shutil.rmtree(out)
try:
    fb.prime(src, os.path.join(scratch, "v2-bad"), transcode={"flow": fb.Image(fb.Codec.JPEG)}, manifest_bin=mbin, dry_run=False)
    raise SystemExit("jpeg of a raw tensor column should fail")
except ValueError as e:
    print("refused:", str(e)[:60])
shutil.rmtree(os.path.join(scratch, "v2-bad"), ignore_errors=True)

if endpoint:
    import boto3

    s3 = boto3.client("s3", endpoint_url=endpoint)
    uri = "s3://bench/check-bake-v2"
    rep = fb.prime(src, uri, transcode={"img": fb.Image(fb.Codec.PNG, short_side=218)}, manifest_bin=mbin, endpoint=endpoint,
                  verify=6, tmpdir=scratch)
    print("s3", rep.text().replace("\n", " | "))
    assert all(v["ok"] for v in rep.verify.values())
    loc, rem = take(os.path.join(scratch, "v2-png-218"), (218, 512)), take(uri, (218, 512), endpoint=endpoint)
    assert all(torch.equal(x[k], y[k]) for x, y in zip(loc, rem) for k in ("img", "flow")), "s3 prime != local prime"
    print("s3 prime (rustfs) == the local prime (img, flow)")
    for o in s3.list_objects_v2(Bucket="bench", Prefix="check-bake-v2/").get("Contents", []):
        s3.delete_object(Bucket="bench", Key=o["Key"])
shutil.rmtree(os.path.join(scratch, "v2-png-218"), ignore_errors=True)
shutil.rmtree(src)
print("ok")
