"""Upload dataset roots to the Modal Volume 'forebay-data' under scratch/, following symlinks (the Volume
gets real files), resumable: a file the local manifest lists with its present size and time is skipped. The Volume
then holds the same files under each root: ones that are gone here (an old manifest version of a dataset indexed
again) are removed there.

  python upload.py ROOT_REL [...]          # paths relative to ~/.cache/claude-scratch
  python upload.py --dry-run [--pack] ROOT_REL [...]   # what would be uploaded and removed, and nothing else
  python upload.py --as wflw-meta/train.tsv ~/data/wflw/meta/train.tsv
  python upload.py --pack ROOT_REL [...]   # many-file roots: ~1 GB tar shards under packs/<root>/ (Volume reads
                                           # cost ~0.3 s per file; shards unpack in parallel on the container)
"""
import collections
import hashlib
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


def stamp(f: pathlib.Path) -> str:
    st = f.stat()
    return f"{st.st_size}-{st.st_mtime_ns}"


def manifest() -> dict[str, str]:
    """What is on the Volume: name -> its stamp when it was uploaded."""
    lines = MANIFEST.read_text().splitlines() if MANIFEST.exists() else []
    return dict(line.split("\t") for line in lines if "\t" in line)


def volume(dry: bool):
    """(the Volume, or None when there is none and this is a dry run; what is on it). A new Volume starts a new
    manifest."""
    vol = modal.Volume.from_name("forebay-data", version=2)
    try:
        vol.hydrate()
        return vol, manifest()
    except modal.exception.NotFoundError:
        print("the Volume forebay-data does not exist: everything is uploaded", flush=True)
    if dry:
        return None, {}
    if MANIFEST.exists():
        MANIFEST.rename(MANIFEST.with_suffix(f".{int(time.time())}.old"))
    return modal.Volume.from_name("forebay-data", create_if_missing=True, version=2), {}


def note(entries: list[tuple[str, str]]) -> None:
    with open(MANIFEST, "a") as m:
        m.write("".join(f"{n}\t{st}\n" for n, st in entries))


def forget(names: set[str]) -> None:
    """Drop `names` from the manifest."""
    keep = [x for x in MANIFEST.read_text().splitlines() if x.split("\t")[0] not in names]
    tmp = MANIFEST.with_suffix(".new")
    tmp.write_text("".join(x + "\n" for x in keep))
    tmp.replace(MANIFEST)


def files(root: pathlib.Path):
    for d, _, names in os.walk(root, followlinks=True):
        for n in names:
            yield pathlib.Path(d) / n


SHARD_BYTES = 1 << 30
TMP = SRC / "modal-pack-tmp"


def pack(vol, roots, done, dry):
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
            now = hashlib.sha256("".join(f"{r}\0{stamp(f)}\n" for f, r in sh).encode()).hexdigest()[:16]
            if done.get(name) == now:
                continue
            if dry:
                print(f"  would upload {name} ({nb / 1e9:.2f} GB)")
                continue
            tmp = TMP / "shard.tar"
            with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
                for f, r in sh:
                    tf.add(str(f.resolve()), arcname=r, recursive=False)
            with vol.batch_upload(force=True) as up:
                up.put_file(str(tmp), "/" + name)
            tmp.unlink()
            note([(name, now)])
            sent += nb
            print(f"  {name} ({len(sh)} files, {nb / 1e9:.2f} GB) {sent / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
        if dry:
            continue
        ix = TMP / "index.json"
        ix.write_text(json.dumps(dict(root=rel, parts=index, files=len(fs), bytes=total)))
        with vol.batch_upload(force=True) as up:
            up.put_file(str(ix), f"/packs/{key}/index.json")
        print(f"  {rel} done", flush=True)


def main(argv):
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    vol, done = volume(dry)
    if argv[:1] == ["--pack"]:
        pack(vol, argv[1:], done, dry)
        return
    gone = set()
    if argv[:1] == ["--as"]:
        pairs = [(pathlib.Path(argv[2]).expanduser(), argv[1])]
    else:
        pairs = [(f, str(f.relative_to(SRC))) for rel in argv for f in files(SRC / rel) if f.is_file()]
        for rel in argv:
            assert (SRC / rel).is_dir(), f"no such root: {SRC / rel}"
        here = {r for _, r in pairs}
        gone = {n for n in done if n not in here and any(n.startswith(rel.strip("/") + "/") for rel in argv)}
    todo = [(f, r) for f, r in pairs if done.get(r) != stamp(f)]
    total = sum(f.stat().st_size for f, _ in todo)
    print(f"{len(pairs)} files, {len(todo)} to upload, {total / 1e9:.2f} GB; {len(gone)} to remove", flush=True)
    if dry:
        by = collections.Counter()
        for f, r in todo:
            by["upload " + max((x for x in argv if r.startswith(x.strip("/") + "/")), key=len, default=r)] += f.stat().st_size
        for n in gone:
            by["remove " + n] = 0
        for k, b in sorted(by.items()):
            print(f"  {k} {b / 1e9:.2f} GB")
        return
    for n in sorted(gone):
        try:
            vol.remove_file(f"/scratch/{n}")
        except FileNotFoundError:
            pass
    if gone:
        forget(gone)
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
        note([(r, stamp(f)) for f, r in batch])
        sent += b
        dt = time.time() - t0
        print(f"{i}/{len(todo)} files, {sent / 1e9:.2f}/{total / 1e9:.2f} GB, {sent / 1e6 / dt:.1f} MB/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
