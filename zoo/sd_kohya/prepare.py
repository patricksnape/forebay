"""kohya-style fine-tuning data from COCO val2017 + LVIS v1 val: per image a tag caption
("zoo_style, " + its LVIS category names, most frequent first) and a subset ("focus": image_id % 3
== 0, num_repeats 3; "base": num_repeats 1), indexed in place (index_table: the JPEGs are not
copied).
python zoo/sd_kohya/prepare.py COCO_VAL2017_DIR LVIS_V1_VAL_JSON OUT"""
import collections
import json
import os
import sys

from forebay.tools.index_files import File, index_table


def build(coco_dir, lvis_json, out):
    d = json.load(open(lvis_json))
    name = {c["id"]: c["name"].replace("_", " ") for c in d["categories"]}
    have = set(os.listdir(coco_dir))
    count = collections.defaultdict(collections.Counter)
    for a in d["annotations"]:
        count[a["image_id"]][a["category_id"]] += 1
    rows = []
    for im in d["images"]:
        fn = im["coco_url"].rsplit("/", 1)[-1]
        if fn not in have or not count.get(im["id"]):
            continue
        tags = [name[c] for c, _ in count[im["id"]].most_common()]
        rows.append({"image": os.path.join(coco_dir, fn), "width": im["width"], "height": im["height"],
                     "caption": ", ".join(["zoo_style"] + tags),
                     "subset": "focus" if im["id"] % 3 == 0 else "base", "image_id": im["id"]})
    os.makedirs(out, exist_ok=True)
    index_table(out, rows, files={"image": File()})
    return len(rows)


if __name__ == "__main__":
    print("images:", build(*sys.argv[1:4]))
