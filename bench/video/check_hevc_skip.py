"""HEVC non-reference skipping, end to end: K400 clips re-encoded as HEVC (x265 with B-frames,
x265 with temporal sub-layers, NVENC with B-frames), ingested, read as strided clips (stride 3:
most pictures are not shown) with forebay.debug(verify=True) (each clip's frames re-decoded on their
own and compared). Passes when no clip fails verification, pictures were skipped (packets_dropped),
and NVDEC and CPU decode give identical batches.
python bench/video/check_hevc_skip.py K400_MP4_DIR SCRATCH"""
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch
import forebay as fb

src_dir, scratch = sys.argv[1:3]
srcs = sorted(glob.glob(os.path.join(src_dir, "*.mp4")))[:6]
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
variants = {
    "x265-b": ["-c:v", "libx265", "-preset", "fast", "-x265-params", "bframes=4:b-pyramid=1:log-level=error"],
    "x265-b-closed": ["-c:v", "libx265", "-preset", "fast", "-x265-params", "bframes=4:b-pyramid=1:open-gop=0:log-level=error"],
    "x265-tl": ["-c:v", "libx265", "-preset", "fast", "-x265-params", "bframes=4:b-pyramid=1:temporal-layers=3:log-level=error"],
    "nvenc-b": ["-c:v", "hevc_nvenc", "-bf", "3", "-preset", "p4"],
}
fb.log.set_level(fb.log.Level.DEBUG)
fb.debug(verify=True, no_skip=os.environ.get("NO_SKIP") == "1")
for name, enc in variants.items():
    if ONLY and name not in ONLY:
        continue
    d = os.path.join(scratch, f"hevc-{name}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "mp4"))
    for s in srcs:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", s, "-an", *enc,
                        "-pix_fmt", "yuv420p", os.path.join(d, "mp4", os.path.basename(s))], check=True)
    lance_uri = os.path.join(d, "ds.lance")
    subprocess.run([sys.executable, "-m", "forebay.tools.ingest_video", lance_uri, os.path.join(d, "mp4"),
                    "--seed", "-1"], check=True, capture_output=True)
    out = {}
    for dec in (os.environ.get("DECODERS", "nvdec,cpu").split(",")):
        p = (fb.Pipeline(fb.Plan(fb.Dataset(lance_uri), global_batch_size=2, seed=0, units=fb.Clips(frames=8, stride=3)),
                         fb.Video(decode=fb.VideoDecode[dec.upper()])).transform(fb.Resize((128, 128))).to_torch("cuda:0"))
        it, got, fails = iter(p), [], 0
        for i, (_, b) in enumerate(it):
            got.append((b["video"].clone(), b["row"].tolist(), b["start"], b["frame"].tolist()))
            fails += int(b["failures"])
            if i == 11:
                break
        c = p._state["stats"]["lanes"][0].counters()
        it.close()
        out[dec] = got
        print(f"{name} {dec}: {len(got)} batches, verification failures {fails}, packets fed "
              f"{c.get('packets_fed')}, non-reference pictures skipped {c.get('packets_dropped')}")
        if fails and os.environ.get("NOASSERT"):
            continue
        assert fails == 0, f"{name} {dec}: frames differ from a separate decode"
        if dec == "nvdec":
            assert c.get("packets_dropped", 0) > 0, f"{name}: nothing skipped"
    # Ground truth: every delivered frame against a full-stream decode (OpenCV / FFmpeg) of its
    # video at the same frame number (resize filters differ: PSNR, not equality).
    _, paths = fb.annotations.row_keys(fb.Dataset(lance_uri))
    full = {}
    worst = 99.0
    for x in out["nvdec"]:
        video, rows, fidx = x[0], x[1], x[3]
        for j, r in enumerate(rows):
            if r not in full:
                cap, fr = cv2.VideoCapture(paths[r]), []
                while True:
                    ok, f = cap.read()
                    if not ok:
                        break
                    fr.append(cv2.resize(f[..., ::-1], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32))
                full[r] = fr
            for t, k in enumerate(fidx[j]):
                if k >= 0:
                    e = ((video[j, t].permute(1, 2, 0).float().cpu().numpy() - full[r][k]) ** 2).mean()
                    worst = min(worst, 10 * np.log10(255 ** 2 / max(e, 1e-9)))
    print(f"{name}: lowest PSNR vs a full-stream decode {worst:.1f} dB")
    assert worst > 28, f"{name}: a frame differs from the full-stream decode"
    same = all(torch.equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(out["nvdec"], out["cpu"]))
    print(f"{name}: NVDEC == CPU batches: {same}")
    assert same
    shutil.rmtree(d)
print("ok")
