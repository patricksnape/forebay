"""Forebay pipeline for track_cotracker: zero-Python Video clips + dense point tracks following HFlip."""

import os

import forebay

import reference as R

FPS = 12.0


def pipeline(
    data_dir: str,
    batch_size: int = 4,
    seed: int = 0,
    decode: forebay.VideoDecode = forebay.VideoDecode.AUTO,
) -> forebay.Pipeline:
    ds = forebay.Dataset(os.path.join(data_dir, "index"))
    plan = forebay.Plan(
        ds,
        global_batch_size=batch_size,
        seed=seed,
        units=forebay.Clips(frames=R.T_CLIP, fps=FPS, at=forebay.Anywhere()),
    )
    return forebay.Pipeline(
        plan,
        forebay.Video("media", decode=decode),
        forebay.Tensor(
            "tracks",
            rate=FPS,
            role=forebay.Role.POINTS_INDEX,
            belongs_to="video",
        ),
        forebay.Tensor("vis", rate=FPS),
    ).transform(forebay.HFlip(0.5))
