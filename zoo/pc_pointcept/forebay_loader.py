"""Forebay pipeline for pc_pointcept: ragged binary PLY point clouds via forebay.Decoder('pointcloud')."""

import forebay


def pipeline(
    index_dir: str, batch_size: int = 16, seed: int = 0
) -> forebay.Pipeline:
    ds = forebay.Dataset(index_dir)
    plan = forebay.Plan(ds, global_batch_size=batch_size, seed=seed)
    return forebay.Pipeline(
        plan,
        forebay.Tensor(
            "cloud",
            decoder=forebay.Decoder("pointcloud", options={"intensity": True}),
        ),
    )
