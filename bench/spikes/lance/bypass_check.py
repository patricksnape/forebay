"""Verify we can resolve Lance blob descriptors to raw (object, offset, len) and read them ourselves."""
import hashlib, random, subprocess
import lance
from lance_gate import SO, uri
ds = lance.dataset(uri("clips4m"), storage_options=SO)
frag = ds.get_fragments()[0]; stem = frag.data_files()[0].path.removesuffix(".lance")
desc = ds.to_table(columns=["payload"], blob_handling="all_descriptions").column("payload").to_pylist()
def pack_key(blob_id): return f"lance/clips4m/data/{stem}/{format(blob_id, '032b')[::-1]}.blob"
rows = random.sample(range(len(desc)), 6) + [len(desc) - 1]
truth = [b for _, b in ds.read_blobs("payload", indices=rows, preserve_order=True)]
for r, want in zip(rows, truth):
    d = desc[r]; key = pack_key(d["blob_id"])
    got = subprocess.run(["curl", "-s", "--aws-sigv4", "aws:amz:us-east-1:s3", "--user", "spike:spikespike",
                          "-H", f"Range: bytes={d['position']}-{d['position'] + d['size'] - 1}",
                          f"http://localhost:9000/bench/{key}"], capture_output=True).stdout
    print(f"row {r:3} blob_id={d['blob_id']} pos={d['position']:>10} -> {key.rsplit('/',1)[1][:8]}... "
          f"match={hashlib.sha256(got).digest() == hashlib.sha256(want).digest()}")
