"""AVA-256 (Codec Avatar Studio) capture indexed in place: one row per (frame, camera) as the official
SingleCaptureDataset enumerates them (frame-major), each a byte range inside the capture's own zips
(the zips store their members uncompressed): the camera's AVIF image, the frame's average texture
(AVIF), its registered mesh vertices (the PLY's float32 x, y, z after its header); the head pose
(3 x 4) and camera index as columns. Nothing is copied or converted.
python zoo/ava256/prepare.py CAPTURE_DECODER_DIR OUT [CAMERA ...]"""
import io
import os
import struct
import sys
import zipfile

import numpy as np
import pandas as pd

import forebay


def member_ranges(path):
    """{member name: (offset of its data, length)} of a stored (uncompressed) zip."""
    out = {}
    with open(path, "rb") as fh, zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path}: {info.filename} is compressed (expected stored members)")
            fh.seek(info.header_offset)
            hdr = fh.read(30)
            n, m = struct.unpack("<HH", hdr[26:30])
            out[info.filename] = (info.header_offset + 30 + n + m, info.file_size)
    return out


def build(d, out, cameras=None):
    frames = pd.read_csv(os.path.join(d, "frame_list.csv"), dtype=str)
    have = sorted(f[3:-4] for f in os.listdir(os.path.join(d, "image")) if f.endswith(".zip"))
    cams = [c for c in (cameras or have) if c in have]
    img = {c: member_ranges(os.path.join(d, "image", f"cam{c}.zip")) for c in cams}
    tex = member_ranges(os.path.join(d, "uv_image", "color.zip"))
    vz = os.path.join(d, "kinematic_tracking", "registration_vertices.zip")
    ver = member_ranges(vz)
    with zipfile.ZipFile(os.path.join(d, "head_pose", "head_pose.zip")) as z:
        pose = {n[:-4]: np.loadtxt(io.BytesIO(z.read(n)), dtype=np.float32) for n in z.namelist()}
    with open(vz, "rb") as fh:  # PLY header length (fixed for every frame of a capture)
        o, _ = next(iter(ver.values()))
        fh.seek(o)
        head = fh.read(512)
        hl = head.index(b"end_header\n") + len(b"end_header\n")
        nv = int(head.split(b"element vertex ")[1].split(b"\n")[0])
    rows = []
    for seg, fr in zip(frames.seg_id, frames.frame_id):
        f6 = f"{int(fr):06d}"
        if f6 not in pose or f"{f6}.ply" not in ver or f"color/{f6}.avif" not in tex:
            continue
        vo, vl = ver[f"{f6}.ply"]
        if vl != hl + nv * 12:
            continue
        for ci, c in enumerate(cams):
            key = f"cam{c}/{f6}.avif"
            if key not in img[c]:
                continue
            io_, il = img[c][key]
            to, tl = tex[f"color/{f6}.avif"]
            r = {"image": (os.path.join(d, "image", f"cam{c}.zip"), io_, il),
                 "avgtex": (os.path.join(d, "uv_image", "color.zip"), to, tl),
                 "verts": (vz, vo + hl, nv * 12),
                 "frame": int(fr), "segment": seg, "camera": ci}
            for k, x in enumerate(pose[f6].reshape(-1)):
                r[f"pose{k}"] = float(x)
            rows.append(r)
    os.makedirs(out, exist_ok=True)
    from forebay.kinds import Kind

    forebay.index.table(out, rows, files={"image": forebay.index.File(kind=Kind(forebay.Codec.AVIF, forebay.Role.IMAGE)), "avgtex": forebay.index.File(kind=Kind(forebay.Codec.AVIF, forebay.Role.IMAGE)),
                                  "verts": forebay.index.File(kind=Kind(forebay.Codec.RAW, forebay.Role.NONE, forebay.DType.FLOAT32, (nv, 3)))})
    return len(rows), cams


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2], sys.argv[3:] or None))
