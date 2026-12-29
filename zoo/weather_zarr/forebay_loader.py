"""Forebay pipeline for weather_zarr: Zarr v3 temporal windows via forebay.index.zarr + Patches."""

import forebay

import reference as R


def pipeline(index_dir: str, batch_size: int = 8, seed: int = 0) -> forebay.Pipeline:
    ds = forebay.Dataset(index_dir)
    # One window is [WIN, C, H, W] cut from the [T, C, H, W] Zarr v3 array along axis 0
    arr_info = ds.sql("SELECT * FROM labels LIMIT 1")
    plan = forebay.Plan(
        ds,
        global_batch_size=batch_size,
        seed=seed,
        units=forebay.Patches((R.WIN, 8, 181, 360), at=forebay.Grid(stride=(1, 8, 181, 360))),
    )
    return forebay.Pipeline(plan, forebay.Tensor("era5"))
