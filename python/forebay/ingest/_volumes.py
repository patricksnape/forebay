"""`forebay.ingest.volumes`: 3D images with label maps as a dataset of chunks, for `forebay.Boxes`.

One row per case. Blob columns:
- `image`: the volume ([C,] D, H, W) as a grid of chunk^3 chunks (edge chunks their real size),
  chunk order d-h-w, each chunk [C, d, h, w] an independent FBZC blob (exact; shuffle filter for
  multi-byte dtypes), so a patch reads only the chunks it touches.
- `label`: the label map (uint8) on the same grid.
- `patch_index` (FBVI): dtypes, shape, chunk shape, every chunk's end offset in `image` and `label`,
  and per label value 1..K its sorted voxel indices (FBZC of the deltas), so patch centres are drawn
  when planning, before any read.
"""

from __future__ import annotations

import json
import os
import pathlib
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any, TypeAlias

import numpy as np

from forebay._typing import NDArray
from forebay._indexed import Indexed
from forebay._inputs import check_names, reading
from forebay._output import check_output
from forebay._paths import location, path_str
from forebay.ingest._common import Progress

#: A case: (image, label[, name]); image / label are paths (NIfTI) or arrays.
_Case: TypeAlias = Sequence[str | os.PathLike[str] | NDArray]

DTYPES = {
    np.dtype("uint8"): 0,
    np.dtype("int16"): 1,
    np.dtype("uint16"): 2,
    np.dtype("float32"): 3,
    np.dtype("int32"): 4,
    np.dtype("float16"): 5,
}
MAGIC = b"FBVI"


def _load(x: str | os.PathLike[str] | NDArray) -> NDArray:
    if isinstance(x, np.ndarray):
        return x
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError(
            "forebay.ingest.volumes: reading NIfTI files needs nibabel: pip install nibabel"
        ) from e

    # (nibabel types load() as FileBasedImage, which lacks dataobj; without nibabel, as in CI,
    # the ignore is unused)
    with reading(path_str(x), "NIfTI"):
        try:
            a: NDArray = np.asanyarray(nib.load(x).dataobj)  # type: ignore[attr-defined, unused-ignore]
        except nib.filebasedimages.ImageFileError as e:
            raise ValueError(e) from None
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
    """Encode one case (image and label volumes) as the three blobs `volumes` stores.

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


def msd_cases(
    task_dir: str | os.PathLike[str], *, split: str = "training"
) -> Iterator[tuple[str, str, str]]:
    """The cases of a task of the Medical Segmentation Decathlon, for `volumes(cases=)`.

    Args:
        task_dir: The task's directory, such as `Task09_Spleen`, which holds `dataset.json`.
        split: The list of `dataset.json` to read.

    Yields:
        Each case's image path, label path and name."""
    task_dir = path_str(task_dir)
    path = os.path.join(task_dir, "dataset.json")
    with reading(path, "JSON"):
        meta = json.loads(pathlib.Path(path).read_text())
    lists = [k for k, v in meta.items() if isinstance(v, list)]
    check_names("forebay.ingest.msd_cases(split=)", [split], lists, path)
    for c in meta[split]:
        if not isinstance(c, dict) or "label" not in c:
            raise ValueError(f"{path}: the cases of {split!r} have no labels")
        yield (
            os.path.join(task_dir, c["image"]),
            os.path.join(task_dir, c["label"]),
            os.path.basename(c["image"]).split(".")[0],
        )


def volumes(
    dataset_dir: str | os.PathLike[str],
    cases: Iterable[_Case],
    *,
    preprocess: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]] | None = None,
    chunk: int = 32,
    level: int = 3,
    frame_kb: int = 16,
    image_threshold: float | None = None,
    rows_per_batch: int = 4,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset of 3D images with label maps, for `Plan(units=forebay.Boxes(...))`.

    Each volume is stored as a grid of chunks, compressed one by one without loss, so a box reads
    only the chunks it touches. The positions of each label's voxels are stored too, so boxes can be
    centered on a label when they are planned.
    `forebay.log` has a line for each case at level debug.

    ```python
    cases = [("ct0.nii.gz", "seg0.nii.gz"), ("ct1.nii.gz", "seg1.nii.gz")]
    written = forebay.ingest.volumes("data/ds", cases)
    ```

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        cases: The cases, each `(image, label)` or `(image, label, name)`. An image or a label is an
            array or the path of a NIfTI file, which needs nibabel. They are read one by one, so a
            generator can make them. The image may have a first axis of channels.
        preprocess: Changes each image and label before they are stored, such as orientation,
            resampling and intensity windows: `preprocess(image, label) -> (image, label)`.
        chunk: The length of a chunk's sides, in voxels.
        level: The Zstandard compression level.
        frame_kb: The size of a chunk's compression frames, in KiB. Small frames decompress faster
            on a GPU.
        image_threshold: Center the boxes of the background only where the image is above this
            value, so that none is centered in air. `None` uses all of the background.
        rows_per_batch: How many volumes are held in memory at a time.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        overwrite: Replace a dataset already at `dataset_dir`. Its files are deleted once the new
            dataset is complete.

    Returns:
        An [`Indexed`][forebay.index.Indexed]: the written dataset as `.dataset`.

    Raises:
        FileExistsError: `dataset_dir` holds a dataset and `overwrite` is false, or files that are
            not a dataset's."""
    from forebay import _table, log
    from forebay import writer as fl
    from forebay.kinds import Kind
    from forebay.options import Codec

    out = location(path_str(dataset_dir))
    check_output("forebay.ingest.volumes", out, overwrite, endpoint)
    progress = Progress("volumes", out)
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
        for i, c in enumerate(cases):
            if i == 0:
                files = [x for x in c[:2] if isinstance(x, (str, os.PathLike))]
                check_output(
                    "forebay.ingest.volumes", out, overwrite, endpoint, map(path_str, files)
                )
            img, lab = _load(c[0]), _load(c[1])
            if preprocess is not None:
                img, lab = preprocess(img, lab)
            name = c[2] if len(c) > 2 else (f"case{i}" if isinstance(c[0], np.ndarray) else c[0])
            a, b, x = encode_case(img, lab, chunk, level, frame_kb, image_threshold)
            shp = (1, *np.shape(img)) if np.ndim(img) == 3 else tuple(np.shape(img))
            rows.append((i, str(name), list(map(int, shp)), int(np.max(lab)), a, b, x))
            log._emit(
                log.Level.DEBUG,
                "ingest",
                f"{name}: {shp} -> {len(a) / 2**20:.1f} MB image, {len(x) / 2**10:.0f} KB index",
            )
            progress.add(1)
            if len(rows) == rows_per_batch:
                yield dict(zip(sch, (list(col) for col in zip(*rows))))
                rows = []
        if rows:
            yield dict(zip(sch, (list(col) for col in zip(*rows))))

    # One volume per record batch; this kind routes it to the box engine.
    chunked = Kind(Codec.VOLUME)
    how = {"chunk": chunk, "frame_kb": frame_kb, "level": level}
    writer = fl.Writer(
        out,
        sch,
        endpoint=endpoint,
        overwrite=overwrite,
        group_rows=1,
        builder="forebay.ingest.volumes",
        kinds={"image": chunked, "label": chunked},
    )
    # How the chunks were encoded, one row: `patches(decompress=forebay.Decompress.AUTO)` reads
    # frame_kb, as GPU decompression needs small frames to pay.
    writer._extra["volumes.arrow"] = _table.encode(
        {k: np.asarray([int(v)], np.int64) for k, v in how.items()}
    )
    written = writer._write_all(batches())
    progress.finish()
    return written
