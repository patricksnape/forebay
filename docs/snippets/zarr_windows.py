# --8<-- [start:store]
import numpy as np
import xarray as xr
import zarr

import forebay

# A small store: one float32 variable over time x lat x lon, in chunks of 8 x 16
# x 16.
root = zarr.open_group("data/climate.zarr", mode="w", zarr_format=3)
t2m = root.create_array(
    "t2m",
    shape=(48, 40, 40),
    chunks=(8, 16, 16),
    dtype="float32",
    dimension_names=("time", "lat", "lon"),
)
t2m[:] = (
    np.random.default_rng(0).standard_normal((48, 40, 40)).astype(np.float32)
)

indexed = forebay.index.zarr("data/climate-index", "data/climate.zarr", "t2m")
# --8<-- [end:store]

# --8<-- [start:grid]
# Windows of 12 steps x 16 x 16, overlapping: a new window every 6 steps and
# every 8 cells. The sizes follow the array's axes: (time, lat, lon).
grid = forebay.Patches((12, 16, 16), at=forebay.Grid(stride=(6, 8, 8)))
plan = forebay.Plan(indexed.dataset, global_batch_size=8, seed=0, units=grid)
print(plan.samples(0), "windows")
# --8<-- [end:grid]

# --8<-- [start:pipe]
tuning = forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=1))
pipe = forebay.Pipeline(
    plan,
    forebay.Tensor("t2m"),
    forebay.Fields("origin_time", "origin_lat", "origin_lon"),
).to_numpy(tuning=tuning)
# --8<-- [end:pipe]

# --8<-- [start:check]
climate = xr.open_zarr("data/climate.zarr", chunks={}, consolidated=False)
reference = climate["t2m"]
for step, batch in pipe.epoch(0):
    for i in range(len(batch["row"])):
        t, lat, lon = (
            int(batch["origin_time"][i]),
            int(batch["origin_lat"][i]),
            int(batch["origin_lon"][i]),
        )
        expected = reference.isel(
            time=slice(t, t + 12),
            lat=slice(lat, lat + 16),
            lon=slice(lon, lon + 16),
        ).values
        assert np.array_equal(batch["t2m"][i], expected)
print(batch["t2m"].shape)
# --8<-- [end:check]
