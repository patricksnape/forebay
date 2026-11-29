"""forebay on pusht as-is: the AV1 mp4 indexed in place (index_files: a sidecar media index under
the dataset directory, the video untouched), decoded on the CPU (libdav1d; NVDEC AV1 needs Ampere+);
one unit per frame anchored at its episode-video time, offsets (-0.1, 0) s, clamped to its episode
(UnitTable clamp: LeRobot pads with the episode's edge frame); states / action chunks gathered from
the parquet table by .offsets, clamped to the episode, with *_is_pad."""
import numpy as np

import forebay
import reference as R


def pipeline(index_uri, d, batch=64, seed=0, decode=forebay.VideoDecode.CPU, cpu_threads=8):
    ep, ts = d["episode"], d["timestamp"]
    period = 1.0 / R.FPS
    di = R.delta_indices(R.DELTAS)
    img = R.DELTAS["observation.image"]
    from_ts = np.asarray([d["episodes"][int(e)][2] for e in ep])
    to_ts = np.asarray([d["episodes"][int(e)][2] + (d["episodes"][int(e)][1] - d["episodes"][int(e)][0]) * period
                        for e in ep])
    anchor = from_ts + ts
    start = anchor + img[0]
    end = start + (img[-1] - img[0]) + period * 1.001  # the clip's length (a hair over: no float short)
    n = len(ep)
    units = forebay.UnitTable(video=(0,) * n, start=tuple(start), end=tuple(end),
                         clamp=tuple(zip(from_ts.tolist(), to_ts.tolist())))
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(index_uri), batch=batch, seed=seed, units=units))
            .video(frames=len(img), offsets=img, size=96, decode=decode)
            .offsets(d["state"], di["observation.state"], groups=ep, key="unit", out="observation.state")
            .offsets(d["action"], di["action"], groups=ep, key="unit", out="action").tuned(forebay.Tuning(video=forebay.tuning.Video(cpu_decoders=cpu_threads))))
