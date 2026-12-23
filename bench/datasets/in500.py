"""Build ImageNet-500/100, the image benchmarks' dataset, from its public source. Provenance: bench/datasets/README.md.

    python bench/datasets/in500.py folder WDS_DIR FULL   # 1. the full ImageNet-500 folder (from the WebDataset tars)
    python bench/datasets/in500.py subset FULL OUT       # 2. its 100-class subset: OUT/{train,val}/folder
    python bench/datasets/in500.py lance OUT             # 3. OUT/{train,val}/lance, OUT/val/lance-sorted (+ manifests)
    python bench/datasets/in500.py spdl OUT              # 4. OUT/val/flist-sorted.txt and OUT/val/spdl-tree
    python bench/datasets/in500.py ffcv OUT ZOO FFCV_PY  # 5. ZOO/ffcv/in500-jpg500.beton, ZOO/ffcv/in500-p50-256.beton
    python bench/datasets/in500.py digest OUT            # each split's folder digest, to compare with the README's

OUT is datasets/in500 under the bench data root (~/.cache/claude-scratch), ZOO datasets/zoo. Steps 2 to 5 are
deterministic: the same FULL gives the same files, row order included. The zoo's forebay indexes and primed datasets
(datasets/zoo/in500-*) are not made here: each zoo bench.py makes its own when its directory is absent.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOADBENCH = os.path.join(HERE, "..", "loadbench")

#: ImageNet's class labels kept: every tenth (0, 10, ..., 990), relabelled label // 10 (0 to 99, contiguous).
KEEP_EVERY = 10
#: The stored row order of the `lance` copies: a permutation of the sorted file list with this seed.
ORDER_SEED = 0


def folder(wds: str, full: str) -> None:
    """Step 1: ImageNet-500 from timm/imagenet-1k-wds: every validation shard, train shards 0000 to 0119."""
    val = sorted(glob.glob(os.path.join(wds, "*validation*.tar")))
    train = [p for p in sorted(glob.glob(os.path.join(wds, "*train-*.tar")))
             if int(p.rsplit("-", 1)[1].split(".")[0]) <= 119]
    if len(val) == 0 or len(train) != 120:
        sys.exit(f"{wds}: want the validation shards and train shards 0000-0119, found {len(val)} and {len(train)}")
    for split, shards in (("val", val), ("train", train)):
        subprocess.run([sys.executable, "-m", "loadbench.wds_to_folder", os.path.join(full, split, "folder"), *shards,
                        "--max-res", "500", "--quality", "90"], cwd=LOADBENCH, check=True)


def subset(full: str, out: str) -> None:
    """Step 2: the classes whose ImageNet label is a multiple of KEEP_EVERY, every image of them, relabelled."""
    for split in ("train", "val"):
        src, dst = os.path.join(full, split, "folder"), os.path.join(out, split, "folder")
        if os.path.exists(dst):
            sys.exit(f"{dst} exists")
        n = 0
        for label in range(0, 1000, KEEP_EVERY):
            d = os.path.join(src, f"{label:04d}")
            os.makedirs(os.path.join(dst, f"{label // KEEP_EVERY:04d}"))
            for name in sorted(os.listdir(d)):
                shutil.copy2(os.path.join(d, name), os.path.join(dst, f"{label // KEEP_EVERY:04d}", name))
                n += 1
        print(f"{split}: {n} images in {1000 // KEEP_EVERY} classes -> {dst}")


def _files(folder_dir: str) -> list[tuple[str, int]]:
    """(absolute path, label) of every image, sorted by path (ImageFolder order)."""
    folder_dir = os.path.abspath(folder_dir)
    return [(os.path.join(folder_dir, c, f), int(c)) for c in sorted(os.listdir(folder_dir))
            for f in sorted(os.listdir(os.path.join(folder_dir, c)))]


def _write_lance(uri: str, files: list[tuple[str, int]]) -> None:
    import forebay
    import lance
    import pyarrow as pa
    from PIL import Image

    sch = pa.schema([pa.field("id", pa.int64()), pa.field("source", pa.string()), lance.blob_field("image"),
                     pa.field("label", pa.int32()), pa.field("width", pa.int32()), pa.field("height", pa.int32())])

    def batches():
        for i in range(0, len(files), 1024):
            chunk = files[i:i + 1024]
            data, sizes = [], []
            for p, _ in chunk:
                with open(p, "rb") as f:
                    data.append(f.read())
                with Image.open(p) as im:
                    sizes.append(im.size)
            yield pa.record_batch([pa.array(range(i, i + len(chunk)), pa.int64()), pa.array([p for p, _ in chunk]),
                                   lance.blob_array(data), pa.array([lb for _, lb in chunk], pa.int32()),
                                   pa.array([w for w, _ in sizes], pa.int32()),
                                   pa.array([h for _, h in sizes], pa.int32())], schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), uri, schema=sch, mode="overwrite",
                        data_storage_version="2.2")
    r = forebay.index.lance(uri, uri)
    print(f"{uri}: {r.rows} rows, manifest {r.manifest_path}")


def lance_copies(out: str) -> None:
    """Step 3: each split as a Lance dataset in a seeded random order; val also in ImageFolder order."""
    import numpy as np

    for split in ("train", "val"):
        files = _files(os.path.join(out, split, "folder"))
        order = np.random.default_rng(ORDER_SEED).permutation(len(files))
        _write_lance(os.path.join(out, split, "lance"), [files[i] for i in order])
        if split == "val":
            _write_lance(os.path.join(out, split, "lance-sorted"), files)


def spdl(out: str) -> None:
    """Step 4: SPDL's inputs for val: a sorted file list, and ImageNet's val/<wnid>/<name>.JPEG tree of symlinks."""
    val = os.path.join(out, "val")
    files = _files(os.path.join(val, "folder"))
    with open(os.path.join(val, "flist-sorted.txt"), "w") as f:
        f.writelines(p + "\n" for p, _ in files)
    # (each class's WordNet id: the prefix of its train file names, n01440764_10027.jpg)
    wnid = {int(c): os.listdir(os.path.join(out, "train", "folder", c))[0].split("_")[0]
            for c in os.listdir(os.path.join(out, "train", "folder"))}
    tree = os.path.join(val, "spdl-tree", "val")
    for p, label in files:
        d = os.path.join(tree, wnid[label])
        os.makedirs(d, exist_ok=True)
        os.symlink(p, os.path.join(d, os.path.splitext(os.path.basename(p))[0] + ".JPEG"))
    print(f"{len(files)} val files -> flist-sorted.txt, spdl-tree")


def ffcv(out: str, zoo: str, ffcv_py: str) -> None:
    """Step 5: the train split as FFCV betons: JPEG as stored (max 500 px), and FFCV's speed recipe at 256 px."""
    os.makedirs(os.path.join(zoo, "ffcv"), exist_ok=True)
    src = os.path.join(out, "train", "folder")
    for name, args in (("in500-jpg500.beton", ["--max-res", "500", "--compress", "1.0"]),
                       ("in500-p50-256.beton", ["--max-res", "256", "--compress", "0.5"])):
        subprocess.run([ffcv_py, "-m", "loadbench.convert_ffcv", src, os.path.join(zoo, "ffcv", name), *args,
                        "--quality", "90"], cwd=LOADBENCH, check=True)


def digest(out: str) -> None:
    """Each split's folder digest: sha256 of `sha256sum` lines ("<sha256>  ./<class>/<file>"), sorted by path."""
    import hashlib

    for split in ("train", "val"):
        root = os.path.join(out, split, "folder")
        lines = []
        for p, _ in _files(root):
            with open(p, "rb") as f:
                lines.append(f"{hashlib.sha256(f.read()).hexdigest()}  ./{os.path.relpath(p, root)}\n")
        print(f"{split}: {len(lines)} files, digest {hashlib.sha256(''.join(lines).encode()).hexdigest()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for step, args in (("folder", ["wds", "full"]), ("subset", ["full", "out"]), ("lance", ["out"]),
                       ("spdl", ["out"]), ("ffcv", ["out", "zoo", "ffcv_py"]), ("digest", ["out"])):
        s = sub.add_parser(step)
        for name in args:
            s.add_argument(name)
    a = ap.parse_args()
    {"folder": lambda: folder(a.wds, a.full), "subset": lambda: subset(a.full, a.out),
     "lance": lambda: lance_copies(a.out), "spdl": lambda: spdl(a.out),
     "ffcv": lambda: ffcv(a.out, a.zoo, a.ffcv_py), "digest": lambda: digest(a.out)}[a.step]()


if __name__ == "__main__":
    main()
