"""Metadata cost: open + fetch all blob descriptors for a dataset with many fragments (one per rank-segment)."""
import time, os, sys
import pyarrow as pa, lance
from lance.blob import blob_field, blob_array
from lance_gate import SO, uri
nfrag, rows = int(sys.argv[1]), int(sys.argv[2])
schema = pa.schema([pa.field("id", pa.int64()), blob_field("payload", dedicated_size_threshold=1 << 40)])
b = pa.record_batch([pa.array(range(rows), pa.int64()), blob_array([os.urandom(1024)] * rows)], schema=schema)
name = f"frags{nfrag}"
t = time.perf_counter()
lance.write_dataset(pa.Table.from_batches([b]), uri(name), schema=schema, mode="overwrite", storage_options=SO,
                    max_rows_per_file=rows // nfrag, max_rows_per_group=rows // nfrag)
print(f"write {nfrag} fragments: {time.perf_counter()-t:.1f}s")
for rep in range(2):
    t = time.perf_counter(); ds = lance.dataset(uri(name), storage_options=SO); t1 = time.perf_counter()
    d = ds.to_table(columns=["payload"], blob_handling="all_descriptions"); t2 = time.perf_counter()
    print(f"  open {1e3*(t1-t):.0f} ms, fragments={len(ds.get_fragments())}, all {d.num_rows} descriptors {1e3*(t2-t1):.0f} ms")
