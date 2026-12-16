import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/imb"), global_batch_size=8, seed=0)
    )
    .image()
    .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    .fields("kind", "quality")  # more dataset attributes, delivered as tensors
    .to_torch("cuda:0")
)

# every key of the next batch: kind, type, dtype, shape, device
print(pipe.batch_schema())
# the names of the category codes in batch["kind"]
print(pipe.attributes().names["kind"])
