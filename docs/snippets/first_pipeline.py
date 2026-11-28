import forebay as fb
from forebay.tools.index_files import index_files

# 1. Index the JPEGs where they are: the manifest points at the files, nothing is copied.
index_files("data/ds", "data/images/**/*.jpg", label="parent")

# 2. What each step contains: 64 images per step, in a seeded order.
plan = fb.Plan(fb.Dataset("data/ds"), batch=64, seed=0)

# 3. How to produce it: decode, random-resized-crop to 224, augment on the GPU, hand to PyTorch.
pipe = (fb.Pipeline(plan)
        .image(size=224)
        .augment(fb.HFlip(0.5), fb.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        .to_torch("cuda:0"))

for step, batch in pipe:
    x, y = batch["image"], batch["label"]   # float32 [64, 3, 224, 224] and int64 [64], on cuda:0
    print(step, tuple(x.shape), x.dtype, tuple(y.shape), y.device)
    if step == 2:
        break
