import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/shapes/ds"), batch=16, seed=0, shuffle=forebay.Shuffle.NONE)
pipe = forebay.Pipeline(plan).image(size=64, crop=forebay.Crop.CENTER).to_dlpack(0)

it = iter(pipe)
t = next(it)[1]["image"]                                       # uint8 [16, 3, 64, 64]

try:                                                           # the byte count must match
    t.reinterpret("float32", [7])
except ValueError as e:
    print("ValueError:", e)
words = t.reinterpret("int32", [16, 3 * 64 * 64 // 4])         # the same bytes as int32 words; consumes `t`
print(words, words.nbytes)                                     # (the failed call left `t` usable)

host = np.empty(words.nbytes, np.uint8)                        # a writable C-contiguous buffer of nbytes
words.copy_to_host(host)                                       # waits for the data, returns when copied
print("copied", host.nbytes, "bytes; first row of pixels:", host[:6])
try:
    words.copy_to_host(host)
except RuntimeError as e:
    print("RuntimeError:", e)
