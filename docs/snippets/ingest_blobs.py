import numpy as np

import forebay as fb
from forebay.tools.index_files import File, index_files, index_table

# encode_blob / decode_blob: forebay's exact, chunked, GPU-decodable codec.
flow = np.random.default_rng(0).normal(size=(64, 64, 2)).astype(np.float32)
blob = fb.encode_blob(flow)                      # float32: shuffle filter chosen from the dtype
back = np.frombuffer(fb.decode_blob(blob), np.float32).reshape(flow.shape)
print(len(blob), "bytes encoded of", flow.nbytes, "; exact:", bool((back == flow).all()))

# Kinds: what a column holds. Indexers infer them from extensions; set_kinds records corrections.
index_files("data/ing_kinds", "data/images/cat/*.jpg")
ds = fb.Dataset("data/ing_kinds")
print(fb.kinds(ds)["image"])
fb.set_kinds(ds, {"image": fb.Kind(fb.Codec.OPAQUE)})            # e.g. you do not want it decoded as an image
print(fb.kinds(ds)["image"].codec)
