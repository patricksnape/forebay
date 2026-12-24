import numpy as np

import forebay

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=16,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(73), forebay.CenterCrop(64))
    .to_dlpack(0)
)

it = pipe.steps()
t = next(it)[1]["image"]  # uint8 [16, 3, 64, 64]

# A reinterpretation must keep the byte count.
try:
    t.reinterpret("float32", [7])
except ValueError as e:
    print("ValueError:", e)
# The same bytes as int32 words. This call consumes `t`, which the failed call
# left usable.
words = t.reinterpret("int32", [16, 3 * 64 * 64 // 4])
print(words, words.nbytes)

# a writable C-contiguous buffer of nbytes
host = np.empty(words.nbytes, np.uint8)
words.copy_to_host(host)  # waits for the data and returns once it is copied
print("copied", host.nbytes, "bytes; first row of pixels:", host[:6])
try:
    words.copy_to_host(host)
except RuntimeError as e:
    print("RuntimeError:", e)
