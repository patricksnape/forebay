"""MPI-Sintel training -> exact forebay dataset: every frame once (original PNG bytes, scene order),
and its flow to the next frame as a byte-shuffled zstd float32 blob (empty on a scene's last frame).

    python -m loadbench.convert_flow_png SINTEL_ROOT OUT_URI [--level 3] [--frames png|zing]
        [--flow shuffle|chunked]

--flow chunked stores the flow as FBZC (independent 32 KiB zstd frames of the shuffled bytes; codec
"shuffle-zstd-chunked"), decompressed on the GPU with nvCOMP.
--frames zing stores each frame as a .zing file instead (exact, ~2x faster decode; read with
.image(format="zing")).

Pairs are 2-frame clips over consecutive rows (units.json: [first row, 2, box]); see loaders/flow.py
forebay_png. Then: forebay-manifest OUT --out OUT/_forebay --blob image --blob flow --column label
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


def fbzc(raw: bytes, cz, chunk: int = 32 << 10, elem: int = 4) -> bytes:
    """FBZC (forebay image lane, ExtraCodec::ShuffleZstdChunked): header, compressed sizes, frames."""
    import struct
    frames = [cz.compress(raw[i:i + chunk]) for i in range(0, len(raw), chunk)]
    head = b"FBZC" + bytes([1, elem, 0, 0]) + struct.pack("<IIQ", chunk, len(frames), len(raw))
    return head + struct.pack(f"<{len(frames)}I", *map(len, frames)) + b"".join(frames)


def main():
    import lance
    import lance.blob
    from lance.blob import blob_array

    root, out = sys.argv[1:3]
    level = int(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else 3
    cz = zs.ZstdCompressor(level)
    flow_codec = sys.argv[sys.argv.index("--flow") + 1] if "--flow" in sys.argv else "shuffle"
    pack_flow = (lambda raw: fbzc(raw, cz)) if flow_codec == "chunked" else cz.compress
    frames = sys.argv[sys.argv.index("--frames") + 1] if "--frames" in sys.argv else "png"
    if frames == "zing":
        from concurrent.futures import ThreadPoolExecutor

        from forebay._forebay import png_to_zing
        pool = ThreadPoolExecutor(os.cpu_count())

        def frame_bytes(paths):
            return list(pool.map(lambda p: png_to_zing(open(p, "rb").read()), paths))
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
                blob_array([pack_flow(shuffle(read_flo(r[1]))) if r[1] else b"" for r in ch])], schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch, mode="overwrite")
    json.dump({"units": units, "extra_rows": extra_rows}, open(os.path.join(out, "units.json"), "w"))
    print(f"{len(rows)} frames, {len(units)} pairs -> {out}")


if __name__ == "__main__":
    main()
