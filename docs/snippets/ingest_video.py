import forebay as fb
from forebay.tools.index_files import index_files

# No ingest: the folder is the dataset. Labels come from the first sub-directory; indexes are built on first touch.
folder = fb.Dataset("data/videos", kind=fb.SourceKind.FOLDER)
pipe = fb.Pipeline(fb.Plan(folder, batch=4, seed=0)).video(frames=8, size=64).to_torch("cuda:0")
for step, batch in pipe:
    print("folder:", tuple(batch["video"].shape), batch["video"].dtype, batch["label"].tolist())
    break

# Indexed in place: one pass with ffprobe now (a media index per file next to the manifest), none at training time.
index_files("data/vid_idx", "data/videos/*/*.mp4", column="video", label="parent")
ds = fb.Dataset("data/vid_idx")
print(sorted(fb.attributes(ds).keys()), fb.attributes(ds).rows, "rows")
pipe = fb.Pipeline(fb.Plan(ds, batch=4, seed=0)).video(frames=8, size=64, column="video").to_torch("cuda:0")
for step, batch in pipe:
    print("indexed:", tuple(batch["video"].shape), batch["label"].tolist())
    break
