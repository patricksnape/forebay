"""Manifest-scale dataset: many rows, small payloads forced to *packed* (like clips), planner metadata columns."""
import os, sys, time
import numpy as np, pyarrow as pa, lance
from lance.blob import blob_field, blob_array
from lance_gate import SO, uri
name, rows, nfrag, payload = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
schema = pa.schema([pa.field("id", pa.int64()), pa.field("duration_s", pa.float32()), pa.field("width", pa.int32()),
                    pa.field("height", pa.int32()), pa.field("fps", pa.float32()),
                    blob_field("payload", inline_size_threshold=0, dedicated_size_threshold=1 << 40)])
per = rows // nfrag; rng = np.random.default_rng(0); blob = os.urandom(payload)
def batches():
    for s in range(0, rows, 65536):
        n = min(65536, rows - s)
        yield pa.record_batch([pa.array(np.arange(s, s + n)), pa.array(rng.uniform(1, 30, n).astype(np.float32)),
                               pa.array(rng.choice([480, 720, 1080], n).astype(np.int32)), pa.array(rng.choice([640, 1280, 1920], n).astype(np.int32)),
                               pa.array(rng.choice([24, 25, 30, 60], n).astype(np.float32)), blob_array([blob] * n)], schema=schema)
t = time.perf_counter()
lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches()), uri(name), schema=schema, mode="overwrite",
                    storage_options=SO, max_rows_per_file=per, max_rows_per_group=min(per, 65536))
ds = lance.dataset(uri(name), storage_options=SO)
print(f"wrote {name}: {ds.count_rows()} rows, {len(ds.get_fragments())} fragments in {time.perf_counter()-t:.1f}s")
