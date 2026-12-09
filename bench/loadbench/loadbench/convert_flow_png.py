"""MPI-Sintel training -> exact forebay dataset: every frame once (original PNG bytes, scene order),
and its flow to the next frame as a byte-shuffled zstd float32 blob (empty on a scene's last frame).

    python -m loadbench.convert_flow_png SINTEL_ROOT OUT_URI [--level 3] [--frames png|fbzc]
        [--flow shuffle|fbzc]

--frames fbzc / --flow fbzc store frames / flow as FBZC blobs (forebay.writer.encode_blob: rgb8 / shuffle
filters, independent 32 KiB zstd chunks): exact, decompressed on the GPU (nvCOMP) or the CPU. Read with
.image(format=fb.ImageFormat.FBZC).transform(forebay.RandomResizedCrop(224), forebay.HFlip()) and the clips extra codec "fbzc".

Pairs are 2-frame clips over consecutive rows (units.json: [first row, 2, box]); see loaders/flow.py
forebay_png. The dataset is then indexed (forebay.lance.index: blobs image and flow, column label).
"""
import json
import os
import sys

import numpy as np
import pyarrow as pa
import zstandard as zs


def read_flo(path):
    with open(path, "rb") as f:
        assert np.fromfile(f, np.float32, 1)[0] == 202021.25
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, 2 * w * h).reshape(h, w, 2)


def shuffle(a):
    return np.ascontiguousarray(a.astype("<f4").view(np.uint8).reshape(-1, 4).T).tobytes()


def main():
    import lance
    import lance.blob
    from lance.blob import blob_array

    root, out = sys.argv[1:3]
    level = int(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else 3
    cz = zs.ZstdCompressor(level)
    flow_codec = sys.argv[sys.argv.index("--flow") + 1] if "--flow" in sys.argv else "shuffle"
    if flow_codec == "fbzc":
        from forebay._forebay import encode_blob
        pack_flow = lambda f: encode_blob(f.astype("<f4").tobytes(), "shuffle", 4, 0, 0, 32 << 10, level)
    else:
        pack_flow = lambda f: cz.compress(shuffle(f))
    frames = sys.argv[sys.argv.index("--frames") + 1] if "--frames" in sys.argv else "png"
    if frames == "fbzc":
        from concurrent.futures import ThreadPoolExecutor

        from forebay._forebay import png_to_fbzc
        pool = ThreadPoolExecutor(os.cpu_count())

        def frame_bytes(paths):
            return list(pool.map(lambda p: png_to_fbzc(open(p, "rb").read(), level), paths))
    else:
        def frame_bytes(paths):
            return [open(p, "rb").read() for p in paths]
    rows, units, extra_rows = [], [], []
    scenes = []
    clean_row = {}  # (scene, frame index) -> row holding that pair's flow (clean pass)
    for ds in ("clean", "final"):
        for scene in sorted(os.listdir(os.path.join(root, "training", ds))):
            scenes.append(f"{ds}/{scene}")
            frames = sorted(os.listdir(os.path.join(root, "training", ds, scene)))
            for i, fn in enumerate(frames):
                flo = os.path.join(root, "training", "flow", scene, f"frame_{i + 1:04d}.flo") if i + 1 < len(frames) else None
                if flo:
                    units.append([len(rows), 2, [0.0, 0.0, 1024.0, 436.0]])
                    if ds == "clean":
                        clean_row[(scene, i)] = len(rows)
                    extra_rows.append(clean_row[(scene, i)])
                # Flow stored once, on the clean pass's rows (final pairs point there).
                rows.append((os.path.join(root, "training", ds, scene, fn), flo if ds == "clean" else None,
                             len(scenes) - 1))
    big = 1 << 40
    sch = pa.schema([pa.field("id", pa.int64()), pa.field("source", pa.string()), pa.field("label", pa.int64()),
                     lance.blob.blob_field("image", dedicated_size_threshold=big),
                     lance.blob.blob_field("flow", dedicated_size_threshold=big)])

    def batches(n=64):
        for s in range(0, len(rows), n):
            ch = rows[s:s + n]
            yield pa.record_batch([
                pa.array(range(s, s + len(ch)), pa.int64()), pa.array([r[0] for r in ch]),
                pa.array([r[2] for r in ch], pa.int64()),
                blob_array(frame_bytes([r[0] for r in ch])),
                blob_array([pack_flow(read_flo(r[1])) if r[1] else b"" for r in ch])], schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch, mode="overwrite")
    import forebay.lance

    forebay.lance.index(out, blobs=["image", "flow"], columns=["label"])
    json.dump({"units": units, "extra_rows": extra_rows}, open(os.path.join(out, "units.json"), "w"))
    print(f"{len(rows)} frames, {len(units)} pairs -> {out}")


if __name__ == "__main__":
    main()
