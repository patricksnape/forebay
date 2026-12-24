import forebay

plan = forebay.Plan(
    forebay.Dataset("data/ds"),
    global_batch_size=16,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
# No torch and no JAX are needed.
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(forebay.Resize(146), forebay.CenterCrop(128))
    .to_numpy(0)
)

for step, batch in pipe.steps():
    img = batch["image"]  # numpy uint8 [16, 3, 128, 128], copied to the host
    print(type(img).__name__, img.dtype, img.shape, batch["label"][:4])
    break
