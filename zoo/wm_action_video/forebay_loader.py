"""Forebay pipeline for wm_action_video: context frames + future goal frame + action chunk via RowTime & RowOffsets."""

import os

import forebay

import reference as R


def pipeline(
    data_dir: str,
    batch_size: int = 16,
    seed: int = 0,
    decode: forebay.VideoDecode = forebay.VideoDecode.AUTO,
) -> forebay.Pipeline:
    ds = forebay.Dataset(os.path.join(data_dir, "index"))
    plan = forebay.Plan(
        ds,
        global_batch_size=batch_size,
        seed=seed,
        units=forebay.Clips(
            frames=len(R.FRAME_OFFSETS),
            offsets=R.FRAME_OFFSETS,
            at=forebay.RowTime("video_time", clamp="episode"),
        ),
    )
    return forebay.Pipeline(
        plan,
        forebay.Video("media", decode=decode),
        forebay.Fields(
            "action",
            rows=forebay.RowOffsets(
                R.ACTION_DELTAS, group="episode", order="frame_index"
            ),
        ),
        forebay.Fields("state"),
    ).transform(forebay.Resize((R.SIZE, R.SIZE)))
