"""LeRobot's pusht dataset with diffusion-policy deltas, loaded with forebay as
it is.

The AV1 mp4 is indexed in place: `index_files` writes a sidecar media index
under the dataset directory and leaves the video untouched. The frames decode on
the CPU with libdav1d, because NVDEC needs an Ampere or newer GPU for AV1. The
batch holds:

- `batch["video"]`: the frames at -0.1 s and 0 s from each anchor frame;
- `batch["observation.state"]` and `batch["action"]`: the state and action
  chunks from the parquet table, with `*_is_pad` flags.
"""

from typing import Any

import numpy as np

import forebay

import reference as R


def pipeline(
    index_uri: str,
    d: dict[str, Any],
    batch: int = 64,
    seed: int = 0,
    decode: forebay.VideoDecode = forebay.VideoDecode.CPU,
    cpu_threads: int = 8,
) -> forebay.Pipeline:
    ep, ts = d["episode"], d["timestamp"]
    period = 1.0 / R.FPS
    di = R.delta_indices(R.DELTAS)
    img = R.DELTAS["observation.image"]
    # Each episode's time span in the shared video.
    from_ts = np.asarray([d["episodes"][int(e)][2] for e in ep])
    to_ts = np.asarray(
        [
            d["episodes"][int(e)][2]
            + (d["episodes"][int(e)][1] - d["episodes"][int(e)][0]) * period
            for e in ep
        ]
    )
    # One unit per frame, anchored at its time in the episode's video.
    anchor = from_ts + ts
    start = anchor + img[0]
    # The clip's length, a hair over so that float rounding cannot cut it short.
    end = start + (img[-1] - img[0]) + period * 1.001
    n = len(ep)
    # Clamping each unit to its episode repeats the edge frame, as LeRobot pads.
    units = forebay.UnitTable(
        video=(0,) * n,
        start=tuple(start),
        end=tuple(end),
        clamp=tuple(zip(from_ts.tolist(), to_ts.tolist())),
    )
    return (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(index_uri),
                global_batch_size=batch,
                seed=seed,
                units=units,
            )
        )
        .video(frames=len(img), offsets=img, decode=decode)
        .transform(forebay.Resize((96, 96)))
        .offsets(
            d["state"],
            di["observation.state"],
            groups=ep,
            key="unit",
            out="observation.state",
        )
        .offsets(d["action"], di["action"], groups=ep, key="unit", out="action")
        .tuned(
            forebay.Tuning(video=forebay.tuning.Video(cpu_decoders=cpu_threads))
        )
    )
