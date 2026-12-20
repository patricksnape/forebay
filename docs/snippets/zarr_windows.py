# Windows of a Zarr v3 array: indexed in place, each window a sample, checked
# against xarray's selection.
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

# Windows of 12 steps x 16 x 16, overlapping: a new window every 6 steps and
# every 8 cells.
window = forebay.Window(
    dims={"time": 12, "lat": 16, "lon": 16},
    stride={"time": 6, "lat": 8, "lon": 8},
)
indexed = forebay.index.zarr(
    "data/climate-windows", "data/climate.zarr", "t2m", window
)

plan = forebay.Plan(indexed.dataset, global_batch_size=8, seed=0)
tuning = forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=256))
pipe = forebay.Pipeline(
    plan, forebay.Tensor("t2m"), forebay.Fields("time", "lat", "lon")
).to_numpy(tuning=tuning)

climate = xr.open_zarr("data/climate.zarr", chunks={}, consolidated=False)
reference = climate["t2m"]
for step, batch in pipe.epoch(0):
    for i in range(len(batch["row"])):
        t, lat, lon = (
            int(batch["time"][i]),
            int(batch["lat"][i]),
            int(batch["lon"][i]),
        )
        expected = reference.isel(
            time=slice(t, t + 12),
            lat=slice(lat, lat + 16),
            lon=slice(lon, lon + 16),
        ).values
        assert np.array_equal(batch["t2m"][i], expected)
print(indexed.rows, "windows;", batch["t2m"].shape)
