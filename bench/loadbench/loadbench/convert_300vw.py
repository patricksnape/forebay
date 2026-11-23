"""300VW subset for W7 (face tracking clips): landmarks, 2 s units with face boxes, JPEG frames.

    python -m loadbench.convert_300vw 300VW_ROOT OUT [--videos 20]

OUT/landmarks.npz   {video: float32 [frames, 68, 2]} (annot/000001.pts = frame 0)
OUT/units.json      [[video index, start s, end s, [x0, y0, x1, y1]]]: 2 s windows, box = landmark
                    extent over the window, 1.25x around its centre (STAR's target_face_scale for
                    uncropped inputs)
OUT/frames/<video>/%06d.jpg   every frame as JPEG (ffmpeg -q:v 2): what frame-based loaders read
OUT/videos.txt      the videos' paths in index order (ingest with --seed -1 to keep it)
"""
import json
import os
import subprocess
import sys

import numpy as np


def read_pts(p):
    with open(p) as f:
        lines = [l.strip() for l in f]
    i = lines.index("{")
    return np.array([[float(v) for v in l.split()] for l in lines[i + 1:i + 69]], np.float32)


def main():
    root, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[sys.argv.index("--videos") + 1]) if "--videos" in sys.argv else 20
    vids = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "vid.avi")))[:n]
    os.makedirs(out, exist_ok=True)
    lm, units, paths = {}, [], []
    fps = 25.0
    for vi, v in enumerate(vids):
        ann = sorted(os.listdir(os.path.join(root, v, "annot")))
        L = np.stack([read_pts(os.path.join(root, v, "annot", a)) for a in ann])
        lm[v] = L
        paths.append(os.path.join(root, v, "vid.avi"))
        win = int(2 * fps)
        for s in range(0, len(L) - win + 1, win):
            p = L[s:s + win].reshape(-1, 2)
            (x0, y0), (x1, y1) = p.min(0), p.max(0)
            cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 1.25 * max(x1 - x0, y1 - y0) / 2
            units.append([vi, s / fps, (s + win) / fps, [float(cx - half), float(cy - half), float(cx + half),
                                                        float(cy + half)]])
        fd = os.path.join(out, "frames", v)
        if not os.path.isdir(fd):
            os.makedirs(fd)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", paths[-1], "-fps_mode", "passthrough",
                            "-q:v", "2", "-start_number", "0", os.path.join(fd, "%06d.jpg")], check=True)
        print(v, len(L), "frames", len(os.listdir(fd)), "jpegs", flush=True)
    np.savez(os.path.join(out, "landmarks.npz"), **lm)
    json.dump(units, open(os.path.join(out, "units.json"), "w"))
    open(os.path.join(out, "videos.txt"), "w").write("\n".join(paths) + "\n")
    print(f"{len(vids)} videos, {len(units)} units")


if __name__ == "__main__":
    main()
