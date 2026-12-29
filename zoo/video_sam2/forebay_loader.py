"""Forebay pipeline for video_sam2: native Video + masklet follower (no AttachMasklet .map), HFlip, GPU prompt."""

import os

import torch

import forebay

import reference as R

FPS = 10.0


def _sample_prompt(b: forebay.Batch) -> forebay.Batch:
    msk = b["mask"].float()
    ys = torch.arange(
        msk.shape[-2], device=msk.device, dtype=torch.float32
    ).view(1, 1, -1, 1)
    xs = torch.arange(
        msk.shape[-1], device=msk.device, dtype=torch.float32
    ).view(1, 1, 1, -1)
    den = msk.sum(dim=(-2, -1)).clamp_min(1.0)
    pts = torch.stack(
        [
            (msk * xs).sum(dim=(-2, -1)) / den,
            (msk * ys).sum(dim=(-2, -1)) / den,
        ],
        dim=-1,
    ).unsqueeze(2)
    return {**b, "prompt_pts": pts}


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
    return (
        forebay.Pipeline(
            plan,
            forebay.Video("media", decode=decode),
            forebay.Tensor(
                "mask", rate=FPS, role=forebay.Role.MASK, belongs_to="video"
            ),
        )
        .transform(forebay.HFlip(0.5))
        .map(_sample_prompt)
    )
