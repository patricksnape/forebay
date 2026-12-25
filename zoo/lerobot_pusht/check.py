"""Robotics (LeRobot v3.0 pusht, diffusion-policy deltas): forebay on the dataset in place (the AV1 mp4
and the parquet table's frames indexed, one row per frame) vs LeRobot's delta_timestamps semantics
(ported). Per sample: state / action rows and *_is_pad == LeRobot's, values equal; video frames == the frames at LeRobot's timestamps
(PyAV / libdav1d decode of the same mp4), padded image deltas at episode starts; every frame an
anchor once per epoch.
python zoo/lerobot_pusht/check.py PUSHT_ROOT INDEX_DIR"""
import os
import sys

import numpy as np

import forebay

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402

root, index_uri = sys.argv[1:3]
r = Report("lerobot_pusht")
L.index(root, index_uri)
d = R.load(root)
n = len(d["episode"])
pipe = L.pipeline(index_uri, batch=64)
v = pipe.plan.view(steps=-(-n // 64))
units = v.samples["unit"]
r.check("every frame an anchor once per epoch", len(np.unique(units[v.samples["epoch"] == 0])) == n, frames=n)

# Reference frames: every frame of the mp4 (PyAV), by presentation time.
import av  # noqa: E402

frames = {}
with av.open(os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4")) as c:
    st = c.streams.video[0]
    for f in c.decode(st):
        frames[round(float(f.pts * st.time_base) * R.FPS)] = f.to_ndarray(format="rgb24")
it = pipe.to_torch("cuda:0").steps()
tab_ok, pad_ok, pix, frame_ok, edge = True, True, [], True, 0
for k, (_, b) in enumerate(it):
    for i, u in enumerate(b["unit"]):
        ref = R.item(d, int(u))
        for key in ("observation.state", "action"):
            tab_ok &= np.array_equal(b[key][i].cpu().numpy(), d[key.split(".")[-1]][ref[key]])
            pad_ok &= np.array_equal(b[f"{key}_is_pad"][i].cpu().numpy(), ref[f"{key}_is_pad"])
        want = [round(t * R.FPS) for t in ref["video_timestamps"]]
        img_pad = ref["observation.image_is_pad"]
        fr = b["frame"][i].cpu().numpy()
        frame_ok &= bool(((fr < 0) == img_pad).all())
        edge += int(img_pad.any())
        for t, w in enumerate(want):
            got = b["video"][i, t].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            pix.append(np.abs(got - frames[w].astype(np.float32)).mean())
    if k == 30:
        break
it.close()
r.check("state / action rows and values == LeRobot's (clamped to the episode)", bool(tab_ok))
r.check("*_is_pad == LeRobot's", bool(pad_ok))
r.check("image deltas padded at episode starts exactly where LeRobot pads (frame -1)", bool(frame_ok),
        samples_with_padding=edge)
r.check("video frames == LeRobot's frames at its timestamps (PyAV decode), mean abs uint8", np.mean(pix) < 2.0,
        mean=float(np.mean(pix)), worst=float(max(pix)))
# Multi-camera (LeRobot datasets with several camera keys): two video columns over one plan. The
# same mp4 as both cameras: their clips must be identical (one plan: same units, starts, draws).
import torch  # noqa: E402


two = index_uri.rstrip("/") + "-twocam"
if not os.path.exists(os.path.join(two, "_forebay")):
    mp4 = os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4")
    a = forebay.attributes(forebay.Dataset(index_uri))
    forebay.index.table(two, {"cam_a": [mp4] * n, "cam_b": [mp4] * n,
                              **{c: np.asarray(a[c]).tolist() for c in ("episode", "frame_index", "video_time")}},
                        file_columns={"cam_a": forebay.index.File(), "cam_b": forebay.index.File()})
img = R.DELTAS["observation.image"]
plan2 = forebay.Plan(forebay.Dataset(two), global_batch_size=16, seed=0,
                     units=forebay.Clips(frames=len(img), offsets=img, at=forebay.RowTime("video_time", clamp="episode"), column="cam_a"))
p2 = (forebay.Pipeline(plan2, forebay.Video("cam_a", name="cam_a", decode=forebay.VideoDecode.CPU),
                       forebay.Video("cam_b", name="cam_b", decode=forebay.VideoDecode.CPU))
      .transform(forebay.Resize((96, 96)), columns=["cam_a", "cam_b"])
      .tuned(forebay.Tuning(video=forebay.tuning.Video(cpu_decoders=8))))
it = p2.to_torch("cuda:0").steps()
_, b2 = next(it)
it.close()
r.check("two cameras (video columns) in one pipeline: synchronised clips",
        bool(torch.equal(b2["cam_a_frame"], b2["cam_b_frame"])) and bool(torch.equal(b2["cam_a"], b2["cam_b"])),
        keys=",".join(k for k in sorted(b2) if k.startswith("cam_")))
# The optimized torch loader's batches against LeRobot's items: the same rows, flags and decoded frames.
from torchcodec.decoders import VideoDecoder  # noqa: E402

VIDEO = os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4")
dec, idx = VideoDecoder(VIDEO, seek_mode="approximate"), np.random.default_rng(0).integers(0, n, 128).tolist()
idx[:2] = [0, n - 1]  # (both ends: padded windows)
img, state, action, pad = O.Batches(d, VIDEO).__getitems__(idx)
same = True
for k, i in enumerate(idx):
    ref = R.item(d, i)
    at = [round(t * dec.metadata.average_fps) for t in ref["video_timestamps"]]
    same &= bool(torch.equal(img[k], dec.get_frames_at(indices=at).data))
    same &= np.array_equal(state[k], d["state"][ref["observation.state"]])
    same &= np.array_equal(action[k], d["action"][ref["action"]]) and np.array_equal(pad[k], ref["action_is_pad"])
r.check("optimized torch: frames, states, actions and is_pad == LeRobot's items", bool(same), items=len(idx))
r.gap("AV1 on the GPU needs an NVDEC with AV1 (not Turing, A100 or H100); others decode it on the CPU (libdav1d)")
r.done()
