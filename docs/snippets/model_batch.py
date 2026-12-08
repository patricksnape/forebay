import forebay

pipe = (
    forebay.Pipeline(forebay.Plan(forebay.Dataset("data/imb"), batch=8, seed=0))
    .image()
    .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    .fields("kind", "quality")  # more dataset attributes, delivered as tensors
    .to_torch("cuda:0")
)

for step, batch in pipe:
    for k, v in batch.items():
        shape = tuple(v.shape) if hasattr(v, "shape") else v
        print(f"{k:9} {type(v).__name__:7} {getattr(v, 'dtype', '')!s:14} {shape}")
    break
print(pipe.attributes().names["kind"])  # the names of the category codes in batch["kind"]
