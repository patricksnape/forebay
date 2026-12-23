"""Build a forebay volume dataset for patch training (`forebay.Boxes`).

3D images with label maps,
e.g. CT / MRI segmentation (NIfTI via nibabel, or numpy arrays).

    python -m forebay.tools.ingest_volumes DATASET_DIR --msd Task09_Spleen [--chunk 32]
    forebay.tools.ingest_volumes.ingest(dataset_dir, [(image, label), ...], preprocess=fn)

One row per case. Blob columns:
- `image`: the volume ([C,] D, H, W) as a grid of chunk^3 chunks (edge chunks their real size),
  chunk order d-h-w, each chunk [C, d, h, w] an independent FBZC blob (exact; shuffle filter for
  multi-byte dtypes), so a patch reads only the chunks it touches.
- `label`: the label map (uint8) on the same grid.
- `patch_index` (FBVI): dtypes, shape, chunk shape, every chunk's end offset in `image` and `label`,
  and per label value 1..K its sorted voxel indices (FBZC of the deltas), so patch centres are drawn
  when planning, before any read.

`preprocess(image, label) -> (image, label)` runs before chunking (orientation, resampling,
intensity windows, foreground crop: prime them in once). Arrays are taken in the order given
(nibabel's: x, y, z); `image` may have a leading channel axis.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np

from forebay._typing import NDArray
from forebay._paths import location

#: A case: (image, label[, name]); image / label are paths (NIfTI) or arrays.
_Case: TypeAlias = Sequence[str | NDArray]

DTYPES = {
    np.dtype("uint8"): 0,
    np.dtype("int16"): 1,
    np.dtype("uint16"): 2,
    np.dtype("float32"): 3,
    np.dtype("int32"): 4,
    np.dtype("float16"): 5,
}
MAGIC = b"FBVI"


def _load(x: str | NDArray) -> NDArray:
    if isinstance(x, np.ndarray):
        return x
    import nibabel as nib

    # (nibabel types load() as FileBasedImage, which lacks dataobj; without nibabel, as in CI,
    # the ignore is unused)
    a: NDArray = np.asanyarray(nib.load(x).dataobj)  # type: ignore[attr-defined, unused-ignore]
    return a


def _image_dtype(a: NDArray) -> NDArray:
    """int16 when the values are integers in range (CT), else float32."""
    if a.dtype in DTYPES:
        return a
    if np.issubdtype(a.dtype, np.integer) or (np.isfinite(a).all() and (a == np.round(a)).all()):
        if a.min() >= -32768 and a.max() <= 32767:
            return a.astype(np.int16)
    return a.astype(np.float32)


def encode_case(
    image: NDArray,
    label: NDArray,
    chunk: int = 32,
    level: int = 3,
    frame_kb: int = 64,
    image_threshold: float | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Encode one case (image and label volumes) as the three blobs `ingest_volumes` stores.

    Args:
        image: The image volume.
        label: The label volume.
        chunk: The side of each cubic chunk, in voxels.
        level: The zstd level.
        frame_kb: The FBZC frame size of each chunk's blobs, in KiB. The frames are independent zstd
            frames: smaller ones give GPU decompression with nvCOMP more parallel work (see
            `patches(decompress=forebay.Decompress.GPU)`), and larger ones compress slightly better.
        image_threshold: If set, background patch centres are restricted to voxels with label 0 and
            some channel above this value, as MONAI's `RandCropByPosNegLabel` does with `image_key`
            and `image_threshold`, so that no patch is centred in air. The centres are stored as
            runs of the linear voxel index, a few hundred KB rather than a list of voxels.

    Returns:
        `(image blob, label blob, index blob)`."""
    from forebay.writer import encode_blob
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
                sl = (
                    slice(z * chunk, (z + 1) * chunk),
                    slice(y * chunk, (y + 1) * chunk),
                    slice(x * chunk, (x + 1) * chunk),
                )
                a = encode_blob(
                    np.ascontiguousarray(img[(slice(None),) + sl]),
                    chunk=frame_kb << 10,
                    level=level,
                )
                b = encode_blob(
                    np.ascontiguousarray(lab[sl]),
                    filter=BlobFilter.NONE,
                    chunk=frame_kb << 10,
                    level=level,
                )
                ib.append(a)
                lb.append(b)
                io += len(a)
                lo += len(b)
                iend.append(io)
                lend.append(lo)
    flat = lab.reshape(-1)
    k = int(flat.max())
    parts = [
        MAGIC,
        struct.pack("<IBBH", 1, DTYPES[img.dtype], 0, 0),
        struct.pack("<4I", C, D, H, W),
        struct.pack("<3I", chunk, chunk, chunk),
        struct.pack("<I", len(iend)),
        np.asarray(iend, "<u8").tobytes(),
        np.asarray(lend, "<u8").tobytes(),
        struct.pack("<I", k),
    ]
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
    meta = json.loads(pathlib.Path(task_dir, "dataset.json").read_text())
    for c in meta[split]:
        yield (
            os.path.join(task_dir, c["image"]),
            os.path.join(task_dir, c["label"]),
            os.path.basename(c["image"]).split(".")[0],
        )


def ingest(
    dataset_dir: str,
    cases: Iterable[_Case],
    chunk: int = 32,
    preprocess: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]] | None = None,
    level: int = 3,
    endpoint: str | None = None,
    rows_per_batch: int = 4,
    frame_kb: int = 16,
    image_threshold: float | None = None,
) -> str:
    """Write `cases` ((image, label[, name]) of paths or arrays, streamed) as `dataset_dir`.

    The dataset is written with `forebay.writer`. `forebay.log` has each case at level
    debug, and at level info a count every minute (`forebay.log.set_progress`) and at the end."""
    from forebay import log
    from forebay import writer as fl
    from forebay.kinds import Kind
    from forebay.options import Codec

    out = location(dataset_dir)
    sch = {
        "id": np.int64,
        "source": str,
        "shape": fl.List(np.int32),
        "label_max": np.int32,
        "image": fl.Blob(),
        "label": fl.Blob(),
        "patch_index": fl.Blob(),
    }

    def batches() -> Iterator[dict[str, Any]]:
        # (the cases stream: one batch of rows_per_batch volumes in memory at a time)
        rows: list[tuple[int, str, list[int], int, bytes, bytes, bytes]] = []
        logged, done = time.monotonic(), 0
        for i, c in enumerate(cases):
            img, lab = _load(c[0]), _load(c[1])
            if preprocess is not None:
                img, lab = preprocess(img, lab)
            name = c[2] if len(c) > 2 else (c[0] if isinstance(c[0], str) else f"case{i}")
            a, b, x = encode_case(img, lab, chunk, level, frame_kb, image_threshold)
            shp = (1, *np.shape(img)) if np.ndim(img) == 3 else tuple(np.shape(img))
            rows.append((i, str(name), list(map(int, shp)), int(np.max(lab)), a, b, x))
            log._emit(
                log.Level.DEBUG,
                "ingest",
                f"{name}: {shp} -> {len(a) / 2**20:.1f} MB image, {len(x) / 2**10:.0f} KB index",
            )
            done += 1
            if (now := time.monotonic()) - logged >= log._progress_s:
                logged = now
                log._emit(log.Level.INFO, "ingest", f"{done:,} volumes encoded for {out}")
            if len(rows) == rows_per_batch:
                yield dict(zip(sch, (list(col) for col in zip(*rows))))
                rows = []
        if rows:
            yield dict(zip(sch, (list(col) for col in zip(*rows))))

    # One volume per record batch; this kind routes it to the box engine.
    chunked = Kind(Codec.VOLUME)
    written = fl.write(
        out,
        sch,
        batches(),
        endpoint=endpoint,
        overwrite=True,
        group_rows=1,
        builder="forebay.tools.ingest_volumes",
        kinds={"image": chunked, "label": chunked},
    )
    _write_codec(out, {"chunk": chunk, "frame_kb": frame_kb, "level": level}, endpoint)
    log._emit(log.Level.INFO, "ingest", f"{written.rows:,} volumes written to {out}")
    return out


def _write_codec(out: str, info: Mapping[str, int], endpoint: str | None = None) -> None:
    """<out>/_forebay/volumes.arrow (one row): how the chunks were encoded.

    patches(decompress=forebay.Decompress.AUTO) reads
    frame_kb: GPU decompression needs small frames to pay."""
    import numpy as np

    from forebay import _table

    from forebay.tools import _manifest as M

    M.amend(
        out.rstrip("/") + "/_forebay",
        {
            "volumes.arrow": _table.encode(
                {k: np.asarray([int(v)], np.int64) for k, v in info.items()}
            )
        },
        endpoint,
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dataset_dir")
    ap.add_argument(
        "--msd", required=True, help="Medical Segmentation Decathlon task folder (dataset.json)"
    )
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--frame-kb", type=int, default=16, help="FBZC frame size (KiB) of chunk blobs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--endpoint", default=None, help="object-store endpoint for an s3:// DATASET_DIR"
    )
    a = ap.parse_args(argv)
    cases = list(msd_cases(a.msd))
    if a.limit:
        cases = cases[: a.limit]
    ingest(
        a.dataset_dir, cases, chunk=a.chunk, level=a.level, endpoint=a.endpoint, frame_kb=a.frame_kb
    )
    print(f"{len(cases)} cases -> {a.dataset_dir}")


if __name__ == "__main__":
    main()
