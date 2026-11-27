"""Upload dataset roots to the Modal Volume 'forebay-data' under scratch/, following symlinks (the Volume
gets real files), resumable: files already listed in the local manifest are skipped.

  python upload.py ROOT_REL [...]          # paths relative to ~/.cache/claude-scratch
  python upload.py --as wflw-meta/train.tsv ~/data/wflw/meta/train.tsv
"""
import os
import pathlib
import sys
import time

import modal

SRC = pathlib.Path.home() / ".cache" / "claude-scratch"
MANIFEST = SRC / "modal-upload-manifest.txt"
BATCH_FILES, BATCH_BYTES = 2000, 2 << 30


def files(root: pathlib.Path):
    for d, _, names in os.walk(root, followlinks=True):
        for n in names:
            yield pathlib.Path(d) / n


def main(argv):
    vol = modal.Volume.from_name("forebay-data", create_if_missing=True, version=2)
    done = set(MANIFEST.read_text().splitlines()) if MANIFEST.exists() else set()
    pairs = []
    if argv[:1] == ["--as"]:
        pairs = [(pathlib.Path(argv[2]).expanduser(), argv[1])]
    else:
        for rel in argv:
            root = SRC / rel
            for f in files(root):
                pairs.append((f, str(f.relative_to(SRC))))
    todo = [(f, r) for f, r in pairs if r not in done and f.is_file()]
    total = sum(f.stat().st_size for f, _ in todo)
    print(f"{len(pairs)} files, {len(todo)} to upload, {total / 1e9:.2f} GB", flush=True)
    t0, sent, i = time.time(), 0, 0
    while i < len(todo):
        batch, b = [], 0
        while i < len(todo) and len(batch) < BATCH_FILES and b < BATCH_BYTES:
            batch.append(todo[i])
            b += todo[i][0].stat().st_size
            i += 1
        with vol.batch_upload(force=True) as up:
            for f, r in batch:
                up.put_file(str(f.resolve()), f"/scratch/{r}")
        with open(MANIFEST, "a") as m:
            m.write("".join(r + "\n" for _, r in batch))
        sent += b
        dt = time.time() - t0
        print(f"{i}/{len(todo)} files, {sent / 1e9:.2f}/{total / 1e9:.2f} GB, {sent / 1e6 / dt:.1f} MB/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
