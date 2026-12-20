"""MPI-Sintel training -> exact forebay dataset: every frame once (original PNG bytes, scene order),
and its flow to the next frame as a byte-shuffled zstd float32 blob (empty on a scene's last frame).

    python -m loadbench.convert_flow_png SINTEL_ROOT OUT_URI [--level 3] [--frames png|fbzc]
        [--flow shuffle|fbzc]

--frames fbzc / --flow fbzc store frames / flow as FBZC blobs (forebay.writer.encode_blob: rgb8 / shuffle
filters, independent 32 KiB zstd chunks): exact, decompressed on the GPU (nvCOMP) or the CPU. Read with
fb.Image(format=fb.ImageFormat.FBZC); the flow column's kind records its codec.

Each row is a frame: `label` numbers its pass and scene, `width` / `height` its size, and `flow_row` the clean pass's
row of its pair, which holds the pair's flow for both passes. Pairs are 2-frame clips of every consecutive pair of a
scene's rows, `fb.Clips(frames=2, group="label", tile=fb.Tile(frames=2, stride=1))`, each reading its flow with
`fb.Tensor("flow", rows=fb.RowAt("flow_row"))`; see loaders/flow.py sintel_pipeline. The dataset is then indexed
(forebay.lance.index: blobs image and flow, columns label, flow_row, width, height).
"""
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
    rows = []
    scenes = []
    clean_row = {}  # (scene, frame index) -> the clean pass's row of that frame, which holds its pair's flow
    for ds in ("clean", "final"):
        for scene in sorted(os.listdir(os.path.join(root, "training", ds))):
            scenes.append(f"{ds}/{scene}")
            frames = sorted(os.listdir(os.path.join(root, "training", ds, scene)))
            for i, fn in enumerate(frames):
                flo = os.path.join(root, "training", "flow", scene, f"frame_{i + 1:04d}.flo") if i + 1 < len(frames) else None
                if ds == "clean":
                    clean_row[(scene, i)] = len(rows)
                # Flow stored once, on the clean pass's rows (final pairs read it there: flow_row).
                rows.append((os.path.join(root, "training", ds, scene, fn), flo if ds == "clean" else None,
                             len(scenes) - 1, clean_row[(scene, i)]))
    big = 1 << 40
    sch = pa.schema([pa.field("id", pa.int64()), pa.field("source", pa.string()), pa.field("label", pa.int64()),
                     pa.field("flow_row", pa.int64()), pa.field("width", pa.int64()), pa.field("height", pa.int64()),
                     lance.blob.blob_field("image", dedicated_size_threshold=big),
                     lance.blob.blob_field("flow", dedicated_size_threshold=big)])

    def batches(n=64):
        for s in range(0, len(rows), n):
            ch = rows[s:s + n]
            yield pa.record_batch([
                pa.array(range(s, s + len(ch)), pa.int64()), pa.array([r[0] for r in ch]),
                pa.array([r[2] for r in ch], pa.int64()), pa.array([r[3] for r in ch], pa.int64()),
                pa.array([1024] * len(ch), pa.int64()), pa.array([436] * len(ch), pa.int64()),
                blob_array(frame_bytes([r[0] for r in ch])),
                blob_array([pack_flow(read_flo(r[1])) if r[1] else b"" for r in ch])], schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch, mode="overwrite")
    import forebay
    import forebay.lance
    from forebay.kinds import Kind, set_kinds

    ix = forebay.lance.index(out, blobs=["image", "flow"], columns=["label", "flow_row", "width", "height"])
    codec = forebay.Codec.FBZC if flow_codec == "fbzc" else forebay.Codec.SHUFFLE_ZSTD
    set_kinds(ix.dataset, {"flow": Kind(codec, forebay.DType.FLOAT32, (436, 1024, 2))})
    pairs = sum(1 for r in rows if r[1] is not None) * 2
    print(f"{len(rows)} frames, {pairs} pairs -> {out}")


if __name__ == "__main__":
    main()
