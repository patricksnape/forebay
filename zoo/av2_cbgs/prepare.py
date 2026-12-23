"""Argoverse 2 Sensor val logs indexed in place (forebay.index.table: the feather / JPEG files untouched):
one row per annotated lidar sweep with its 7 ring cameras' nearest frames (by timestamp), the log
and an annotation set `av2` with the sweep's categories (Tags).
python zoo/av2_cbgs/prepare.py AV2_VAL_DIR OUT"""
import json
import os
import sys

import numpy as np
import pyarrow.feather as feather

import forebay

CAMS = ("ring_front_center", "ring_front_left", "ring_front_right", "ring_rear_left", "ring_rear_right",
        "ring_side_left", "ring_side_right")


def build(root, out):
    rows, cats, names = [], [], {}
    for li, log in enumerate(sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))):
        a = feather.read_table(os.path.join(root, log, "annotations.feather"))
        ts, cat = a.column("timestamp_ns").to_numpy(), a.column("category").to_pylist()
        cam_ts = {c: np.sort([int(f[:-4]) for f in os.listdir(os.path.join(root, log, "sensors/cameras", c))])
                  for c in CAMS}
        for t in np.unique(ts):
            row = {"lidar": os.path.join(root, log, "sensors/lidar", f"{t}.feather"), "log": li, "timestamp_ns": int(t)}
            for c in CAMS:
                ct = cam_ts[c][np.abs(cam_ts[c] - t).argmin()]
                row[c] = os.path.join(root, log, "sensors/cameras", c, f"{ct}.jpg")
            rows.append(row)
            cs = sorted({names.setdefault(x, len(names)) for x, tt in zip(cat, ts) if tt == t})
            cats.append(cs)
    os.makedirs(out, exist_ok=True)
    forebay.index.table(out, rows, file_columns={"lidar": forebay.index.File()} | {c: forebay.index.File() for c in CAMS})
    ann = forebay.annotations.annotate(forebay.Dataset(out), "av2")
    ann.from_table({"lidar": [r["lidar"] for r in rows], "cats": [",".join(map(str, c)) for c in cats]},
                   on="lidar", columns={"cats": forebay.annotations.Tags()})
    ann.commit()
    json.dump({"cats": cats, "names": names}, open(os.path.join(out, "av2_meta.json"), "w"))
    return len(rows), names


if __name__ == "__main__":
    print(build(*sys.argv[1:3]))
