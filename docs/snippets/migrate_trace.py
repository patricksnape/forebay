# One step of four samples, traced from the plan: which rows, which byte ranges,
# how many GET requests after merging, and how long those requests take. Nothing
# is read or decoded.
import os
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

import forebay
from forebay import writer


class Noise:
    """64 deterministic images of different sizes, written once into one
    file."""

    def __len__(self) -> int:
        return 64

    def __getitem__(self, i: int) -> dict:
        side = 128 + (37 * i) % 128
        image = np.random.default_rng(i).integers(
            0, 256, (side, side, 3), dtype=np.uint8
        )
        return {"image": image, "label": i % 4}


schema = {"image": writer.Image(), "label": np.int64}
packed = forebay.index.from_loader(
    "data/packed", Noise(), schema, overwrite=True
).dataset


def byte_ranges(
    ds: forebay.Dataset, rows: list[int]
) -> list[tuple[str, int, int]]:
    """Each row's file and [start, end) bytes, from the manifest (see "The
    manifest")."""
    manifest = zipfile.ZipFile(ds.manifest_path())

    def table(name: str) -> pa.Table:
        return ipc.open_file(pa.py_buffer(manifest.read(name))).read_all()

    group = table("groups.arrow").to_pylist()[0]  # this dataset is one group
    index = table("index/part-00000.arrow").to_pylist()
    name = os.path.basename(
        table("objects.arrow")["path"][group["image.object"]].as_py()
    )
    return [
        (
            name,
            group["image.base"] + index[r]["image.rel"],
            group["image.base"] + index[r]["image.rel"] + index[r]["image.len"],
        )
        for r in rows
    ]


def trace(
    ds: forebay.Dataset, shuffle: forebay.options.ShuffleSpec
) -> tuple[list[int], int]:
    """The rows of step 0 and the GET requests that read them."""
    plan = forebay.Plan(ds, global_batch_size=4, seed=0, shuffle=shuffle)
    view = (
        forebay.Pipeline(plan)
        .image()
        .transform(forebay.Resize((128, 128)))
        .plan_view(steps=2)
    )
    rows = view.samples["row"][view.samples["step"] == 0].tolist()
    gets = int(view.steps["gets"][0])
    # One stream, 25 ms per request, 1 GB/s: the time from issuing the step's
    # reads to having its bytes.
    ms = view.estimate(latency_ms=25, bandwidth_gbps=1, concurrency=1)["io_ms"][
        0
    ]
    print(
        f"{shuffle}: rows {rows}, {int(view.steps['reads'][0])} reads -> {gets} GETs, "
        f"{view.steps['fetched'][0] / 1e3:.0f} KB fetched for {view.steps['bytes'][0] / 1e3:.0f} KB, "
        f"bytes in hand after {ms:.0f} ms"
    )
    return rows, gets


rows, gets = trace(packed, forebay.Shuffle.GLOBAL)
for name, start, end in sorted(byte_ranges(packed, rows), key=lambda r: r[1]):
    print(f"  {name} [{start:,}, {end:,})")
# rows 43 and 44 are neighbours: their two ranges go out as one request
assert gets == 3

rows, gets = trace(packed, forebay.Runs(4))
for name, start, end in byte_ranges(packed, sorted(rows)):
    print(f"  {name} [{start:,}, {end:,})")
assert gets == 1  # four adjacent ranges: one request

# The toy images indexed in place: one file per image, so one request per sample
# in any order.
in_place = forebay.Dataset("data/ds")
for shuffle in (forebay.Shuffle.GLOBAL, forebay.Runs(4)):
    rows, gets = trace(in_place, shuffle)
    assert gets == 4
