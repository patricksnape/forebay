"""Index the 300VW face data (bench/loadbench convert_300vw's Lance datasets under META) for forebay, and write the
face tracks next to it as annotation sets. Nothing is copied: each index is a forebay manifest in the Lance
dataset's directory, and the annotation sets are new manifest versions. Idempotent: what exists is kept.

- `META/lance`: the 20 videos; annotation set `tracks`, one span per 2 s face track (units.json) with its face box
  `box_x0 .. box_y1` (source pixels);
- `META/lance-precrop`: one pre-cut video per track (precrop.json); annotation set `face`, each row's face box (the
  centred square the pre-cut scaled the track's box x 1.2 to);
- `META/lance-jpeg`: the JPEG frames, one row per frame in frame order; annotation set `tracks`, each frame's track
  number `track` and the track's face box (frames after a video's last track belong to none).

python zoo/faces_star/prepare.py META"""
import json
import os
import sys

import numpy as np

import forebay

#: The frame rate of 300VW's videos.
FPS = 25


def _index(meta: str, lance_dir: str) -> forebay.Dataset:
    """The Lance dataset `META/lance_dir`, indexed for forebay (its media, number, string and list columns)."""
    import lance

    uri = os.path.join(meta, lance_dir)
    if not os.path.exists(os.path.join(uri, "_forebay")):
        schema = lance.dataset(uri).schema
        cols = [f.name for f in schema if not str(f.type).startswith("extension") and str(f.type) != "bool"]
        forebay.index.lance(uri, uri, columns=cols)
    return forebay.Dataset(uri)


def _annotate(ds: forebay.Dataset, name: str, table: dict, **kw: str) -> None:
    if name in forebay.annotations.list_annotations(ds):
        return
    ann = forebay.annotations.annotate(ds, name)
    ann.from_table(table, on="key", **kw)
    ann.commit()


def _box_table(boxes: list) -> dict:
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    return {c: b[:, i].tolist() for i, c in enumerate(forebay.units.box_columns("box"))}


def tracks(meta: str) -> list:
    """units.json: per track `[video, t0, t1, [x0, y0, x1, y1]]`, times in seconds, box in source pixels."""
    return json.load(open(os.path.join(meta, "units.json")))


def main(meta: str) -> None:
    units = tracks(meta)
    # Videos: one span per track, with its box.
    ds = _index(meta, "lance")
    keys = forebay.row_keys(ds)
    _annotate(ds, "tracks", {"key": [keys[u[0]] for u in units], "t0": [u[1] for u in units],
                             "t1": [u[2] for u in units], **_box_table([u[3] for u in units])},
              start="t0", end="t1")
    # Pre-cut videos: the face box of each row.
    pc = json.load(open(os.path.join(meta, "precrop.json")))
    side = pc["side"]
    b0 = side / 1.2
    ds = _index(meta, "lance-precrop")
    keys = forebay.row_keys(ds)
    box = ((side - b0) / 2, (side - b0) / 2, (side + b0) / 2, (side + b0) / 2)
    _annotate(ds, "face", {"key": keys, **_box_table([box] * len(keys))})
    # Frames: each frame's track and the track's box.
    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    counts = [len(os.listdir(os.path.join(meta, "frames", v))) for v in vids]
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ds = _index(meta, "lance-jpeg")
    keys = forebay.row_keys(ds)
    rows, track, boxes = [], [], []
    for k, (v, t0, t1, b) in enumerate(units):
        f0, f1 = round(t0 * FPS), round(t1 * FPS)
        for r in range(int(first[v]) + f0, int(first[v]) + f1):
            rows.append(r)
            track.append(k)
            boxes.append(b)
    _annotate(ds, "tracks", {"key": [keys[r] for r in rows], "track": track, **_box_table(boxes)})


if __name__ == "__main__":
    main(sys.argv[1])
