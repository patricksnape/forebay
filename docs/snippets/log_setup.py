import forebay

forebay.log.set_level(forebay.log.Level.DEBUG)
forebay.log.set_sink(forebay.log.File("data/forebay.log"))

indexed = forebay.index.files(
    "data/ds",
    "data/images/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
plan = forebay.Plan(indexed.dataset, global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0")
)
for step, batch in pipe.epoch(0):
    pass

forebay.log.flush()
print(open("data/forebay.log").read())
