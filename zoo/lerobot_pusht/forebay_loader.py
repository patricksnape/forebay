"""LeRobot's pusht dataset with diffusion-policy deltas, loaded with forebay.

`index` indexes LeRobot's frame table in place, one row per frame: its episode,
its index in the episode, its time in the shared AV1 mp4, its state and action.
The video is not copied: every row names the one mp4, whose media index is
written once under the dataset directory. The frames decode on the CPU with
libdav1d, because the NVDEC of many GPUs (the A100 included) lacks AV1. The batch holds:

- `batch["video"]`: the frames at -0.1 s and 0 s from each anchor frame;
- `batch["observation.state"]` and `batch["action"]`: the state and action
  chunks, with `*_is_pad` flags.
"""

import os

import numpy as np

import forebay

import reference as R


def index(root: str, out: str) -> str:
    """The per-frame dataset of the pusht release under `root`, written to `out`
    once (an existing one is kept); returns `out`."""
    if os.path.exists(os.path.join(out, "_forebay")):
        return out
    d = R.load(root)
    mp4 = os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4")
    ep = d["episode"]
    first = np.asarray([d["episodes"][int(e)][0] for e in ep])
    from_ts = np.asarray([d["episodes"][int(e)][2] for e in ep])
    forebay.index.table(
        out,
        {
            "media": [mp4] * len(ep),
            "episode": ep.tolist(),
            "frame_index": (np.arange(len(ep)) - first).tolist(),
            # The frame's time in the shared video.
            "video_time": (from_ts + d["timestamp"]).tolist(),
            # (float32, as LeRobot stores them)
            "observation.state": [
                np.asarray(x, np.float32) for x in d["state"]
            ],
            "action": [np.asarray(x, np.float32) for x in d["action"]],
        },
        file_columns={"media": forebay.index.File()},
    )
    return out


def pipeline(
    data: str,
    batch: int = 64,
    seed: int = 0,
    decode: forebay.VideoDecode = forebay.VideoDecode.CPU,
    cpu_threads: int = 8,
) -> forebay.Pipeline:
    """`data`: the dataset `index` writes."""
    img = R.DELTAS["observation.image"]
    di = R.delta_indices(R.DELTAS)

    def neighbours(deltas: list[int]) -> forebay.RowOffsets:
        # Neighbour rows within the episode, clamped to its edges as LeRobot
        # pads.
        return forebay.RowOffsets(deltas, group="episode", order="frame_index")

    # One clip per frame, anchored at its time in the video; frames before the
    # episode's first repeat it, as LeRobot pads.
    plan = forebay.Plan(
        forebay.Dataset(data),
        global_batch_size=batch,
        seed=seed,
        units=forebay.Clips(
            frames=len(img),
            offsets=img,
            at=forebay.RowTime("video_time", clamp="episode"),
        ),
    )
    return (
        forebay.Pipeline(
            plan,
            forebay.Video(decode=decode),
            forebay.Fields(
                "observation.state",
                rows=neighbours(di["observation.state"]),
            ),
            forebay.Fields("action", rows=neighbours(di["action"])),
        )
        .transform(forebay.Resize((96, 96)))
        .tuned(
            forebay.Tuning(video=forebay.tuning.Video(cpu_decoders=cpu_threads))
        )
    )
