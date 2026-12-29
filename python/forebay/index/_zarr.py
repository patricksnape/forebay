"""`forebay.index.zarr`: index a Zarr v3 array in place. `forebay._windows` reads the index."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from typing import Any

import numpy as np

from forebay import _manifest as M
from forebay._indexed import Indexed
from forebay._output import Reindex
from forebay._paths import location, path_str
from forebay._windows import CHUNKS, SIDECAR

#: The Zarr data types a window lane delivers, by name.
_DTYPES = {
    "bool": "bool",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "float16": "float16",
    "float32": "float32",
    "float64": "float64",
}
#: The Blosc compressors and shuffles the lane decodes.
_BLOSC_CNAMES = ("lz4", "lz4hc", "zstd")
_BLOSC_SHUFFLES = ("noshuffle", "shuffle")


def _zarr_v2_to_v3(path: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Convert a Zarr v2 `.zarray` metadata dict into the v3 dict shape `index_zarr` reads."""
    if raw.get("zarr_format") != 2:
        raise ValueError(f"{path}: not a Zarr v2 array (.zarray with zarr_format 2)")
    if raw.get("order", "C") != "C":
        raise ValueError(f"{path}: Fortran-order Zarr v2 arrays are not supported (order='C' is)")
    if raw.get("filters"):
        raise ValueError(
            f"{path}: Zarr v2 filters {raw.get('filters')!r} are not supported"
        )
    dt = np.dtype(raw["dtype"])
    if dt.newbyteorder("=").name not in _DTYPES:
        raise ValueError(
            f"{path}: data type {dt.name!r} is not supported (one of {sorted(_DTYPES)} is)"
        )
    endian = "big" if dt.byteorder == ">" else "little"
    codecs: list[dict[str, Any]] = [{"name": "bytes", "configuration": {"endian": endian}}]
    comp = raw.get("compressor")
    if comp is not None:
        cid = comp.get("id")
        if cid == "zstd":
            codecs.append({"name": "zstd", "configuration": {"checksum": False}})
        elif cid == "blosc":
            shuf = {0: "noshuffle", 1: "shuffle"}.get(int(comp.get("shuffle", 1)))
            if shuf is None:
                raise ValueError(
                    f"{path}: blosc shuffle {comp.get('shuffle')!r} is not supported (0 or 1 is)"
                )
            codecs.append(
                {
                    "name": "blosc",
                    "configuration": {"cname": comp.get("cname"), "shuffle": shuf},
                }
            )
        else:
            raise ValueError(
                f"{path}: Zarr v2 compressor {cid!r} is not supported ('zstd' or 'blosc' is)"
            )
    sep = raw.get("dimension_separator", ".")
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": raw["shape"],
        "data_type": dt.newbyteorder("=").name,
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": raw["chunks"]},
        },
        "chunk_key_encoding": {"name": "v2", "configuration": {"separator": sep}},
        "codecs": codecs,
        "fill_value": raw.get("fill_value"),
    }


def _zarr_meta(path: str) -> dict[str, Any]:
    v3_path = os.path.join(path, "zarr.json")
    v2_path = os.path.join(path, ".zarray")
    if os.path.exists(v3_path):
        with open(v3_path) as f:
            meta: dict[str, Any] = json.load(f)
        if meta.get("zarr_format") != 3 or meta.get("node_type") != "array":
            raise ValueError(
                f"{path}: not a Zarr v3 array (zarr.json with zarr_format 3 and node_type array)"
            )
        return meta
    if os.path.exists(v2_path):
        with open(v2_path) as f:
            raw: dict[str, Any] = json.load(f)
        return _zarr_v2_to_v3(path, raw)
    raise ValueError(f"{path}: not a Zarr v3 or v2 array (missing zarr.json / .zarray)")


def _codecs(path: str, meta: dict[str, Any], item: int) -> tuple[bool, list[str]]:
    """(big endian, the bytes-to-bytes codecs as written) of an array.

    Or why the engine cannot decode it."""
    big, chain = False, []
    codecs = meta.get("codecs") or []
    if not codecs or codecs[0].get("name") != "bytes":
        names = [c.get("name") for c in codecs]
        raise ValueError(
            f"{path}: codecs {names}: forebay reads arrays whose first codec is 'bytes' (no "
            "'transpose' or 'sharding_indexed'), followed by 'zstd' or 'blosc'"
        )
    big = (codecs[0].get("configuration") or {}).get("endian", "little") == "big" and item > 1
    for c in codecs[1:]:
        name, conf = c.get("name"), c.get("configuration") or {}
        if name == "zstd":
            if conf.get("checksum"):
                raise ValueError(
                    f"{path}: zstd with checksums is not supported (checksum=False is)"
                )
            chain.append("zstd")
        elif name == "blosc":
            if conf.get("cname") not in _BLOSC_CNAMES:
                raise ValueError(
                    f"{path}: blosc with cname {conf.get('cname')!r} is not supported (one of "
                    f"{list(_BLOSC_CNAMES)} is)"
                )
            if conf.get("shuffle", "noshuffle") not in _BLOSC_SHUFFLES:
                raise ValueError(
                    f"{path}: blosc with shuffle {conf.get('shuffle')!r} is not supported (one of "
                    f"{list(_BLOSC_SHUFFLES)} is)"
                )
            chain.append("blosc")
        else:
            raise ValueError(
                f"{path}: the codec {name!r} is not supported: forebay decodes 'zstd' and 'blosc' "
                "on the CPU"
            )
    return big, chain


def _fill(meta: dict[str, Any], dtype: np.dtype[Any]) -> bytes:
    v = meta.get("fill_value")
    if isinstance(v, str) and v.startswith("0x"):
        return int(v, 16).to_bytes(dtype.itemsize, "big")[::-1]
    if v is None:
        v = 0
    names = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
    return np.asarray(
        names.get(v, v) if isinstance(v, str) else v, dtype.newbyteorder("<")
    ).tobytes()


def index_zarr(
    manifest_dir: str | os.PathLike[str],
    store_dir: str | os.PathLike[str],
    array: str,
    *,
    overwrite: bool = False,
) -> Indexed:
    """Index a Zarr v3 or v2 array in place: one dataset row, the array.

    It is read window by window under `forebay.Patches`. The index records the array's chunk grid,
    data type, codecs and each chunk's byte range beside the manifest, and copies nothing. The array
    is a column named after it, of kind `Kind(Codec.ZARR, dtype, shape)`. Its windows are the
    plan's: `Plan(units=forebay.Patches((...), at=forebay.Grid()))`.

    ```python
    indexed = forebay.index.zarr("data/era5-index", "data/era5.zarr", "t2m")
    plan = forebay.Plan(indexed.dataset, global_batch_size=16, seed=0,
                        units=forebay.Patches((24, 64, 64), at=forebay.Grid()))
    ```

    Args:
        manifest_dir: The local directory to write the index into.
        store_dir: The Zarr store: a local directory.
        array: The array's path in the store (`""`: the store is the array).
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        An `Indexed`: the array as `.dataset`, ready for `forebay.Plan`.

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: The store is not local or not Zarr v3, or its data type, chunk grid or codecs
            are ones the engine does not read (sharding, `transpose`, codecs other than `zstd` and
            `blosc` with LZ4 or Zstandard and byte or no shuffle)."""
    manifest_dir = path_str(manifest_dir)
    store_dir = path_str(store_dir)
    from forebay import Dataset
    from forebay.kinds import Kind, set_kinds
    from forebay.options import Codec, dtype_of
    from forebay.index._files import index_table

    if "://" in store_dir or "://" in manifest_dir:
        raise ValueError("forebay.index.zarr reads a local store into a local index")
    place = Reindex("forebay.index.zarr", manifest_dir, overwrite)
    path = os.path.abspath(os.path.join(store_dir, array))
    meta = _zarr_meta(path)
    dt = meta.get("data_type")
    if dt not in _DTYPES:
        raise ValueError(f"{path}: data type {dt!r} is not supported (one of {sorted(_DTYPES)} is)")
    dtype = np.dtype(_DTYPES[dt])
    grid = meta.get("chunk_grid") or {}
    if grid.get("name") != "regular":
        raise ValueError(f"{path}: chunk grid {grid.get('name')!r}: forebay reads regular grids")
    shape = [int(n) for n in meta["shape"]]
    chunks = [int(n) for n in grid["configuration"]["chunk_shape"]]
    big, codecs = _codecs(path, meta, dtype.itemsize)
    enc: dict[str, Any] = meta.get("chunk_key_encoding") or {"name": "default"}
    sep = (enc.get("configuration") or {}).get(
        "separator", "/" if enc.get("name") == "default" else "."
    )
    if enc.get("name") not in ("default", "v2"):
        raise ValueError(f"{path}: chunk key encoding {enc.get('name')!r} is not supported")
    names = [
        str(n) if n is not None else f"dim_{i}"
        for i, n in enumerate(meta.get("dimension_names") or [None] * len(shape))
    ]
    grid_n = [math.ceil(s / c) for s, c in zip(shape, chunks)]
    lens = np.full(int(np.prod(grid_n)), -1, np.int64)
    for i, coords in enumerate(np.ndindex(*grid_n)):
        key = (("c" + sep) if enc.get("name") == "default" else "") + sep.join(map(str, coords))
        try:
            lens[i] = os.path.getsize(os.path.join(path, key) if key else os.path.join(path, "c"))
        except FileNotFoundError:
            pass
    dest = location(manifest_dir)
    os.makedirs(dest, exist_ok=True)
    name = os.path.basename(path.rstrip("/")) or "array"
    ix = index_table(dest, {"source": [path]}, overwrite=True)
    # (the array's kind routes a Tensor of it under a Grid to the box engine)
    set_kinds(
        Dataset(dest),
        {name: Kind(Codec.ZARR, dtype=dtype_of(dtype, "index.zarr"), shape=tuple(shape))},
    )
    ix = place.done(replace(ix, manifest_path=M.current(os.path.join(dest, "_forebay"))))
    np.save(os.path.join(dest, CHUNKS), lens)
    side = {
        "array": path,
        "name": name,
        "dims": names,
        "shape": shape,
        "chunks": chunks,
        "dtype": dtype.name,
        "big_endian": big,
        "codecs": codecs,
        "fill": _fill(meta, dtype).hex(),
        "key_encoding": enc.get("name"),
        "separator": sep,
    }
    with open(os.path.join(dest, SIDECAR), "w") as f:
        json.dump(side, f)
    return ix
