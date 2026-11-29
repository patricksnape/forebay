import numpy as np

import forebay

# encode_blob / decode_blob: forebay's exact, chunked, GPU-decodable codec.
flow = np.random.default_rng(0).normal(size=(64, 64, 2)).astype(np.float32)
blob = forebay.encode_blob(flow)                      # float32: shuffle filter chosen from the dtype
back = np.frombuffer(forebay.decode_blob(blob), np.float32).reshape(flow.shape)
print(len(blob), "bytes encoded of", flow.nbytes, "; exact:", bool((back == flow).all()))

# Kinds: what a column holds. Indexers infer them from extensions; set_kinds records corrections.
forebay.index.files("data/ing_kinds", "data/images/cat/*.jpg")
ds = forebay.Dataset("data/ing_kinds")
print(forebay.kinds(ds)["image"])
forebay.set_kinds(ds, {"image": forebay.Kind(forebay.Codec.OPAQUE)})            # e.g. you do not want it decoded as an image
print(forebay.kinds(ds)["image"].codec)
