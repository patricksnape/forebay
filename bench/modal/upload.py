"""Upload dataset roots to the Modal Volume 'forebay-data' under scratch/, following symlinks (the Volume
gets real files), resumable: files already listed in the local manifest are skipped.

  python upload.py ROOT_REL [...]          # paths relative to ~/.cache/claude-scratch
  python upload.py --as wflw-meta/train.tsv ~/data/wflw/meta/train.tsv
  python upload.py --pack ROOT_REL [...]   # many-file roots: ~1 GB tar shards under packs/<root>/ (Volume reads
                                           # cost ~0.3 s per file; shards unpack in parallel on the container)
"""
import json
import tarfile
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


SHARD_BYTES = 1 << 30
TMP = SRC / "modal-pack-tmp"


def pack(vol, roots, done):
    """Each root -> packs/<root with / as __>/part-NNNNN.tar (+ index.json listing the parts and their bytes),
    members named relative to SRC (symlinks dereferenced). One shard on local disk at a time."""
    TMP.mkdir(exist_ok=True)
    for rel in roots:
        key = rel.strip("/").replace("/", "__")
        fs = sorted((f, str(f.relative_to(SRC))) for f in files(SRC / rel) if f.is_file())
        shards, cur, b = [], [], 0
        for f, r in fs:
            n = f.stat().st_size
            if cur and b + n > SHARD_BYTES:
                shards.append(cur)
                cur, b = [], 0
            cur.append((f, r))
            b += n
        if cur:
            shards.append(cur)
        total = sum(f.stat().st_size for f, _ in fs)
        print(f"{rel}: {len(fs)} files, {total / 1e9:.2f} GB, {len(shards)} shards", flush=True)
        index, t0, sent = [], time.time(), 0
        for i, sh in enumerate(shards):
            name = f"packs/{key}/part-{i:05d}.tar"
            nb = sum(f.stat().st_size for f, _ in sh)
            index.append(dict(part=name, files=len(sh), bytes=nb))
            if name in done:
                continue
            tmp = TMP / "shard.tar"
            with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
                for f, r in sh:
                    tf.add(str(f.resolve()), arcname=r, recursive=False)
            with vol.batch_upload(force=True) as up:
                up.put_file(str(tmp), "/" + name)
            tmp.unlink()
            with open(MANIFEST, "a") as m:
                m.write(name + "\n")
            sent += nb
            print(f"  {name} ({len(sh)} files, {nb / 1e9:.2f} GB) {sent / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
        ix = TMP / "index.json"
        ix.write_text(json.dumps(dict(root=rel, parts=index, files=len(fs), bytes=total)))
        with vol.batch_upload(force=True) as up:
            up.put_file(str(ix), f"/packs/{key}/index.json")
        print(f"  {rel} done", flush=True)


def main(argv):
    vol = modal.Volume.from_name("forebay-data", create_if_missing=True, version=2)
    if argv[:1] == ["--pack"]:
        done = set(MANIFEST.read_text().splitlines()) if MANIFEST.exists() else set()
        pack(vol, argv[1:], done)
        return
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
