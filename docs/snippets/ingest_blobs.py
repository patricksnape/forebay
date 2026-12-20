import numpy as np

import forebay

# encode_blob / decode_blob: forebay's exact, chunked, GPU-decodable codec.
flow = np.random.default_rng(0).normal(size=(64, 64, 2)).astype(np.float32)
# the shuffle filter is chosen from the dtype, float32
blob = forebay.writer.encode_blob(flow)
back = np.frombuffer(forebay.writer.decode_blob(blob), np.float32).reshape(
    flow.shape
)
exact = bool((back == flow).all())
assert exact
print(len(blob), "bytes encoded of", flow.nbytes, "; exact:", exact)

# Kinds: how a column's bytes decode. Indexers infer them from extensions; set_kinds
# records corrections.
forebay.index.files("data/ing_kinds", "data/images/cat/*.jpg")
ds = forebay.Dataset("data/ing_kinds")
print(forebay.kinds.kinds(ds)["image"])
# For example, when the column should not be decoded as an image:
forebay.kinds.set_kinds(ds, {"image": forebay.kinds.Kind(forebay.Codec.OPAQUE)})
print(forebay.kinds.kinds(ds)["image"].codec)
