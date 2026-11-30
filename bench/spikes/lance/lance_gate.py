"""Lance gate: does reading blobs through Lance get >=90% of raw ranged-GET throughput?

write:   build blob datasets on the S3 endpoint (rows of random bytes, plan order = row order)
layout:  list files and blob descriptors (contiguity / alignment of consecutive blobs)
read:    sequential (primed) and random (indexed) read_blobs throughput
"""
import argparse, os, time, random
from concurrent.futures import ThreadPoolExecutor
import pyarrow as pa
import lance
from lance.blob import blob_field, blob_array

SO = dict(aws_endpoint="http://localhost:9000", aws_access_key_id="spike", aws_secret_access_key="spikespike",
          aws_region="us-east-1", allow_http="true")

DEDICATED = int(os.environ.get("DEDICATED", str(1 << 40)))  # primed profile: never dedicated

def uri(name): return f"s3://bench/lance/{name}"

def write(name, rows, size, rows_per_batch, version, jitter=0.0):
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("meta", pa.float32()), blob_field("payload", dedicated_size_threshold=DEDICATED)])
    def batches():
        for start in range(0, rows, rows_per_batch):
            n = min(rows_per_batch, rows - start)
            yield pa.record_batch([pa.array(range(start, start + n), pa.int64()),
                                   pa.array([0.5] * n, pa.float32()),
                                   blob_array([os.urandom(int(size * random.uniform(1 - jitter, 1 + jitter))) for _ in range(n)])], schema=schema)
    t = time.perf_counter()
    lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches()), uri(name), schema=schema,
                        mode="overwrite", storage_options=SO, data_storage_version=version)
    print(f"write {name}: {rows} x {size>>10} KiB in {time.perf_counter()-t:.1f}s")

def layout(name):
    t = time.perf_counter(); ds = lance.dataset(uri(name), storage_options=SO)
    print(f"open {name}: {1e3*(time.perf_counter()-t):.0f} ms, version={ds.version}, "
          f"storage={ds.data_storage_version}, fragments={len(ds.get_fragments())}")
    for f in ds.get_fragments():
        for df in f.data_files(): print("  data file:", df.path)
    d = ds.to_table(columns=["payload"], blob_handling="all_descriptions").column("payload").combine_chunks()
    print("  descriptor type:", d.type)
    rows = d.to_pylist()
    print("  first descriptors:", rows[:3])
    pos = [r.get("position") for r in rows]; sz = [r.get("size") for r in rows]
    if None not in pos:
        gaps = [pos[i+1] - (pos[i] + sz[i]) for i in range(len(pos) - 1)]
        print(f"  contiguous: {sum(g == 0 for g in gaps)}/{len(gaps)} gaps==0, min/max gap {min(gaps)}/{max(gaps)}; "
              f"4KiB-aligned starts: {sum(p % 4096 == 0 for p in pos)}/{len(pos)}")

def read(name, batch, order, io_buffer_size, reps, pipeline):
    ds = lance.dataset(uri(name), storage_options=SO)
    n = ds.count_rows(); idx = list(range(n))
    for r in range(reps):
        if order == "random": random.shuffle(idx)
        def one(s):
            out = ds.read_blobs("payload", indices=idx[s:s+batch], io_buffer_size=io_buffer_size, preserve_order=True)
            return sum(len(b) for _, b in out)
        t = time.perf_counter()
        with ThreadPoolExecutor(pipeline) as ex:
            total = sum(ex.map(one, range(0, n, batch)))
        dt = time.perf_counter() - t
        print(f"read {name} {order:10} batch={batch:<5} pipe={pipeline} io_buf={io_buffer_size}: {total/dt/1e9:.2f} GB/s "
              f"({n/dt:.0f} rows/s, {dt:.1f}s)", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "layout", "read"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--size-kb", type=int, default=4096)
    ap.add_argument("--rows-per-batch", type=int, default=32)
    ap.add_argument("--version", default="stable")
    ap.add_argument("--jitter", type=float, default=0.0, help="payload size uniform in size*(1±jitter)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--order", default="sequential", choices=["sequential", "random"])
    ap.add_argument("--io-buffer-size", type=int, default=None)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--pipeline", type=int, default=1, help="concurrent read_blobs calls in flight")
    a = ap.parse_args()
    if a.cmd == "write": write(a.name, a.rows, a.size_kb << 10, a.rows_per_batch, a.version, a.jitter)
    elif a.cmd == "layout": layout(a.name)
    else: read(a.name, a.batch, a.order, a.io_buffer_size, a.reps, a.pipeline)
