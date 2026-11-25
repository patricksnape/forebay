"""webdataset shards of COCO val2017 + captions (the layout OpenCLIP trains on): per image,
key.jpg, key.txt (its first caption) and key.captions (all five, one per line); 10 shards.
python zoo/clip_wds/prepare.py COCO_VAL2017_DIR CAPTIONS_VAL2017_JSON OUT"""
import collections
import io
import json
import os
import sys
import tarfile


def build(img_dir, caps_json, out, shards=10):
    d = json.load(open(caps_json))
    caps = collections.defaultdict(list)
    for a in d["annotations"]:
        caps[a["image_id"]].append(a["caption"].strip().replace("\n", " "))
    ims = sorted(d["images"], key=lambda x: x["id"])
    os.makedirs(out, exist_ok=True)
    per = -(-len(ims) // shards)
    for s in range(shards):
        with tarfile.open(os.path.join(out, f"coco-{s:04d}.tar"), "w") as tf:
            for im in ims[s * per:(s + 1) * per]:
                key = f"{im['id']:012d}"
                for ext, data in (("jpg", open(os.path.join(img_dir, im["file_name"]), "rb").read()),
                                  ("txt", caps[im["id"]][0].encode()),
                                  ("captions", "\n".join(caps[im["id"]]).encode())):
                    ti = tarfile.TarInfo(f"{key}.{ext}")
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
    return len(ims)


if __name__ == "__main__":
    n = build(*sys.argv[1:4])
    from forebay.tools.index_shards import index

    index(sys.argv[3], pattern="*.tar", text_ext=("txt", "captions"))
    print("images:", n)
