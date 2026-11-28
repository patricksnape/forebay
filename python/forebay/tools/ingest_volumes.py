"""Build a forebay volume dataset (Lance) for patch training (.patches).

3D images with label maps,
e.g. CT / MRI segmentation (NIfTI via nibabel, or numpy arrays).

    python -m forebay.tools.ingest_volumes OUT_URI --msd Task09_Spleen [--chunk 32]
    forebay.tools.ingest_volumes.ingest(out, [(image, label), ...], preprocess=fn)

One row per case. Blob columns:
- `image`: the volume ([C,] D, H, W) as a grid of chunk^3 chunks (edge chunks their real size), chunk
  order d-h-w, each chunk [C, d, h, w] an independent FBZC blob (exact; shuffle filter for
  multi-byte dtypes), so a patch reads only the chunks it touches.
- `label`: the label map (uint8) on the same grid.
- `patch_index` (FBVI): dtypes, shape, chunk shape, every chunk's end offset in `image` and `label`,
  and per label value 1..K its sorted voxel indices (FBZC of the deltas), so patch centres are drawn
  when planning, before any read.

`preprocess(image, label) -> (image, label)` runs before chunking (orientation, resampling,
intensity windows, foreground crop: bake them in once). Arrays are taken in the order given
(nibabel's: x, y, z); `image` may have a leading channel axis.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TypeAlias

import numpy as np

from forebay._typing import NDArray
from forebay._paths import location

#: A case: (image, label[, name]); image / label are paths (NIfTI) or arrays.
_Case: TypeAlias = Sequence[str | NDArray]

PACK_ALL = 1 << 40
DTYPES = {np.dtype("uint8"): 0, np.dtype("int16"): 1, np.dtype("uint16"): 2, np.dtype("float32"): 3,
          np.dtype("int32"): 4, np.dtype("float16"): 5}
MAGIC = b"FBVI"


def _load(x: str | NDArray) -> NDArray:
    if isinstance(x, np.ndarray):
        return x
    import nibabel as nib

    # (nibabel types load() as FileBasedImage, which lacks the NIfTI images' dataobj)
    return np.asanyarray(nib.load(x).dataobj)  # type: ignore[attr-defined]


def _image_dtype(a: NDArray) -> NDArray:
    """int16 when the values are integers in range (CT), else float32."""
    if a.dtype in DTYPES:
        return a
    if np.issubdtype(a.dtype, np.integer) or (np.isfinite(a).all() and (a == np.round(a)).all()):
        if a.min() >= -32768 and a.max() <= 32767:
            return a.astype(np.int16)
    return a.astype(np.float32)


def encode_case(image: NDArray, label: NDArray, chunk: int = 32, level: int = 3, frame_kb: int = 64,
                image_threshold: float | None = None) -> tuple[bytes, bytes, bytes]:
    """(image blob, label blob, index blob) of one case.

    frame_kb: FBZC frame size of each chunk's
    blobs (independent zstd frames: smaller ones give GPU decompression (nvCOMP) more parallel work,
    see patches(decompress=fb.Decompress.GPU); larger compress slightly better). image_threshold: background
    centres are then only voxels with label 0 and any channel > threshold (MONAI
    RandCropByPosNegLabel's image_key / image_threshold: e.g. no crops centred in air), stored as runs
    of the linear voxel index (a few hundred KB, not a voxel list)."""
    from forebay import encode_blob
    from forebay.options import BlobFilter

    img = _image_dtype(np.asarray(image))
    if img.ndim == 3:
        img = img[None]
    if img.ndim != 4:
        raise ValueError(f"image: [C,] D, H, W, got shape {image.shape}")
    lab = np.asarray(label)
    if lab.ndim == 4 and lab.shape[0] == 1:
        lab = lab[0]
    if lab.shape != img.shape[1:]:
        raise ValueError(f"label shape {lab.shape} != image spatial shape {img.shape[1:]}")
    if lab.min() < 0 or lab.max() > 255:
        raise ValueError("label values must be 0..255")
    lab = lab.astype(np.uint8)
    C, D, H, W = img.shape
    gd, gh, gw = (-(-D // chunk), -(-H // chunk), -(-W // chunk))
    ib: list[bytes] = []
    lb: list[bytes] = []
    iend: list[int] = []
    lend: list[int] = []
    io = lo = 0
    for z in range(gd):
        for y in range(gh):
            for x in range(gw):
                sl = (slice(z * chunk, (z + 1) * chunk), slice(y * chunk, (y + 1) * chunk),
                      slice(x * chunk, (x + 1) * chunk))
                a = encode_blob(np.ascontiguousarray(img[(slice(None),) + sl]), chunk=frame_kb << 10, level=level)
                b = encode_blob(np.ascontiguousarray(lab[sl]), filter=BlobFilter.NONE, chunk=frame_kb << 10, level=level)
                ib.append(a)
                lb.append(b)
                io += len(a)
                lo += len(b)
                iend.append(io)
                lend.append(lo)
    flat = lab.reshape(-1)
    k = int(flat.max())
    parts = [MAGIC, struct.pack("<IBBH", 1, DTYPES[img.dtype], 0, 0), struct.pack("<4I", C, D, H, W),
             struct.pack("<3I", chunk, chunk, chunk), struct.pack("<I", len(iend)),
             np.asarray(iend, "<u8").tobytes(), np.asarray(lend, "<u8").tobytes(), struct.pack("<I", k)]
    for v in range(1, k + 1):
        idx = np.flatnonzero(flat == v).astype("<u4")
        d = np.diff(idx, prepend=np.uint32(0)).astype("<u4")
        enc = encode_blob(d, filter=BlobFilter.SHUFFLE, level=level) if len(idx) else b""
        parts += [struct.pack("<QQ", len(idx), len(enc)), enc]
    if image_threshold is not None:
        # Optional section "BGRN": runs (start, length) of valid background voxels.
        ok = (flat == 0) & np.any(img.reshape(C, -1) > image_threshold, axis=0)
        e = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
        runs = np.stack([starts, ends - starts], 1).astype("<u4").reshape(-1)
        enc = encode_blob(runs, filter=BlobFilter.SHUFFLE, level=level) if len(starts) else b""
        parts += [b"BGRN", struct.pack("<QQ", len(starts), len(enc)), enc]
    return b"".join(ib), b"".join(lb), b"".join(parts)


def msd_cases(task_dir: str, split: str = "training") -> Iterator[tuple[str, str, str]]:
    """(image path, label path, case name) of a Medical Segmentation Decathlon task folder."""
    meta = json.load(open(os.path.join(task_dir, "dataset.json")))
    for c in meta[split]:
        yield (os.path.join(task_dir, c["image"]), os.path.join(task_dir, c["label"]),
               os.path.basename(c["image"]).split(".")[0])


def ingest(out: str, cases: Iterable[_Case], chunk: int = 32,
           preprocess: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]] | None = None, level: int = 3,
           storage_options: dict[str, str] | None = None, manifest: bool = True, rows_per_batch: int = 4, manifest_bin: str | None = None,
           frame_kb: int = 16, image_threshold: float | None = None) -> str:
    """Write `cases` ((image, label[, name]) of paths or arrays) to `out` and build its manifest."""
    out = location(out)
    import lance
    import pyarrow as pa
    from lance.blob import blob_array, blob_field

    sch = pa.schema([pa.field("id", pa.int64()), pa.field("source", pa.string()),
                     pa.field("shape", pa.list_(pa.int32(), 4)), pa.field("label_max", pa.int32()),
                     blob_field("image", dedicated_size_threshold=PACK_ALL),
                     blob_field("label", dedicated_size_threshold=PACK_ALL),
                     blob_field("patch_index", dedicated_size_threshold=PACK_ALL)],
                    metadata={"forebay.volumes": json.dumps({"chunk": chunk})})
    cases = list(cases)

    def batches() -> Iterator[pa.RecordBatch]:
        for s in range(0, len(cases), rows_per_batch):
            rows: list[tuple[int, str, list[int], int, bytes, bytes, bytes]] = []
            for i, c in enumerate(cases[s:s + rows_per_batch]):
                img, lab = _load(c[0]), _load(c[1])
                if preprocess is not None:
                    img, lab = preprocess(img, lab)
                name = c[2] if len(c) > 2 else (c[0] if isinstance(c[0], str) else f"case{s + i}")
                a, b, x = encode_case(img, lab, chunk, level, frame_kb, image_threshold)
                shp = (1, *np.shape(img)) if np.ndim(img) == 3 else tuple(np.shape(img))
                rows.append((s + i, str(name), list(map(int, shp)), int(np.max(lab)), a, b, x))
                print(f"  {name}: {shp} -> {len(a) / 2**20:.1f} MB image, {len(x) / 2**10:.0f} KB index", flush=True)
            cols = list(zip(*rows))
            yield pa.record_batch([pa.array(cols[0], pa.int64()), pa.array(cols[1]),
                                   pa.array(cols[2], pa.list_(pa.int32(), 4)), pa.array(cols[3], pa.int32()),
                                   blob_array(list(cols[4])), blob_array(list(cols[5])), blob_array(list(cols[6]))],
                                  schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch, mode="overwrite",
                        storage_options=storage_options or None)
    if manifest:
        build_manifest(out, storage_options, manifest_bin)
    _write_codec(out, {"chunk": chunk, "frame_kb": frame_kb, "level": level}, storage_options)
    return out


def _write_codec(out: str, info: Mapping[str, int], storage_options: Mapping[str, str] | None = None) -> None:
    """<out>/_forebay/volumes.json: how the chunks were encoded.

    patches(decompress=fb.Decompress.AUTO) reads
    frame_kb: GPU decompression needs small frames to pay."""
    import json

    data = json.dumps(info).encode()
    if "://" not in out:
        os.makedirs(os.path.join(out, "_forebay"), exist_ok=True)
        with open(os.path.join(out, "_forebay", "volumes.json"), "wb") as f:
            f.write(data)
        return
    import pyarrow.fs as pafs

    fs, path = pafs.FileSystem.from_uri(out)
    with fs.open_output_stream(path.rstrip("/") + "/_forebay/volumes.json") as f:
        f.write(data)


def build_manifest(uri: str, storage_options: Mapping[str, str] | None = None, manifest_bin: str | None = None) -> None:
    """Run forebay-manifest (`manifest_bin`, else forebay-manifest on PATH) for a volume dataset."""
    import shutil
    import subprocess

    exe = manifest_bin or shutil.which("forebay-manifest")
    cmd = [exe or "forebay-manifest", uri, "--out", f"{uri.rstrip('/')}/_forebay", "--blob", "image",
           "--blob", "label", "--blob", "patch_index", "--column", "label_max",
           *[x for k, v in (storage_options or {}).items() for x in ("--storage-option", f"{k}={v}")]]
    if exe is None:
        print("forebay-manifest not found; build the manifest with:\n  " + " ".join(cmd))
        return
    subprocess.run(cmd, check=True)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--msd", required=True, help="Medical Segmentation Decathlon task folder (dataset.json)")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--frame-kb", type=int, default=16, help="FBZC frame size (KiB) of chunk blobs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V")
    ap.add_argument("--manifest-bin", default=None, help="forebay-manifest executable (default: on PATH)")
    a = ap.parse_args(argv)
    cases = list(msd_cases(a.msd))
    if a.limit:
        cases = cases[:a.limit]
    so = dict(kv.split("=", 1) for kv in a.storage_option)
    ingest(a.out, cases, chunk=a.chunk, level=a.level, storage_options=so, manifest_bin=a.manifest_bin,
           frame_kb=a.frame_kb)
    print(f"{len(cases)} cases -> {a.out}")


if __name__ == "__main__":
    main()
