"""Pre-cropped 300VW units for W7: every 2 s unit cut out around its face box (with room for the
loaders' size/shift jitter: 1.2x the box) and re-encoded as its own small H.264 video.

    python -m loadbench.precrop_300vw W7_DIR [--side 308] [--jobs 6]

W7_DIR/precrop/u%04d.mp4   side x side, H.264 CRF 20, keyframe every 0.5 s
W7_DIR/precrop.json        per unit: [video index, first frame, frames, [X0, Y0, S] the source square
                           (pixels) the stored frames cover]; the unit's box in stored pixels is the
                           centred square of side side / 1.2. Squares past the frame are shifted in.
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys


def main():
    w7 = sys.argv[1]
    side = int(sys.argv[sys.argv.index("--side") + 1]) if "--side" in sys.argv else 308
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    units = json.load(open(os.path.join(w7, "units.json")))
    paths = open(os.path.join(w7, "videos.txt")).read().split()
    os.makedirs(os.path.join(w7, "precrop"), exist_ok=True)
    meta = []

    def size(p):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height", "-of", "csv=p=0", p], capture_output=True, text=True).stdout
        return tuple(int(x) for x in out.strip().split(","))

    sizes = {p: size(p) for p in paths}

    def one(i):
        v, t0, t1, (x0, y0, x1, y1) = units[i]
        f0, n = int(round(t0 * 25)), int(round(t1 * 25)) - int(round(t0 * 25))
        W, H = sizes[paths[v]]
        S = min(1.2 * max(x1 - x0, y1 - y0), W, H)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        # Whole, even pixels (the crop filter rounds otherwise, and chroma needs even offsets).
        S = int(S) // 2 * 2
        X0 = int(min(max(cx - S / 2, 0), W - S)) // 2 * 2
        Y0 = int(min(max(cy - S / 2, 0), H - S)) // 2 * 2
        out = os.path.join(w7, "precrop", f"u{i:04d}.mp4")
        if not os.path.exists(out):
            vf = (f"select='between(n,{f0},{f0 + n - 1})',setpts=N/25/TB,"
                  f"crop={S}:{S}:{X0}:{Y0},scale={side}:{side}:flags=bilinear")
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", paths[v], "-vf", vf,
                            "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-force_key_frames", "expr:gte(t,n_forced*0.5)",
                            "-sc_threshold", "0", "-an", out], check=True)
        return [v, f0, n, [X0, Y0, S]]

    with cf.ThreadPoolExecutor(jobs) as ex:
        meta = list(ex.map(one, range(len(units))))
    json.dump({"side": side, "units": meta}, open(os.path.join(w7, "precrop.json"), "w"))
    print(f"{len(meta)} pre-cropped units at {side}^2")


if __name__ == "__main__":
    main()
