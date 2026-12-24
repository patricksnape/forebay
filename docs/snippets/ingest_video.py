import forebay

# No ingest: the folder is the dataset. Labels come from the first
# sub-directory, and the indexes are built on first touch.
folder = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            folder,
            global_batch_size=4,
            seed=0,
            units=forebay.Clips(frames=8),
        ),
        forebay.Video(),
        forebay.Fields("label"),
    )
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    print(
        "folder:",
        tuple(batch["video"].shape),
        batch["video"].dtype,
        batch["label"].tolist(),
    )
    break

# Indexed in place: one pass over each file's packets at indexing time writes a
# media index per file next to the manifest, so training runs none.
forebay.index.files(
    "data/vid_idx",
    "data/videos/*/*.mp4",
    column="video",
    fields_from_path=forebay.index.PARENT,
)
ds = forebay.Dataset("data/vid_idx")
print(
    sorted(forebay.attributes(ds).keys()), forebay.attributes(ds).rows, "rows"
)
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            ds,
            global_batch_size=4,
            seed=0,
            units=forebay.Clips(frames=8, column="video"),
        ),
        forebay.Video("video"),
        forebay.Fields("label"),
    )
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    print("indexed:", tuple(batch["video"].shape), batch["label"].tolist())
    break
