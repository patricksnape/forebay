import forebay as fb

ds = fb.Dataset("data/vds")   # 8 videos, 4 s (6 videos) or 6 s (2 videos)


def first(plan, **kw):
    _, b = next(iter(fb.Pipeline(plan).video(frames=8, size=32, **kw).to_torch("cuda:0")))
    return b


# Default: one unit per video, a random clip anywhere in it.
b = first(fb.Plan(ds, batch=4, seed=0))
print("videos   units", b["unit"], "rows", b["row"], "starts", [round(s, 2) for s in b["start"]])

# Segments: a unit every 2 s, so long videos weigh more. Each clip starts inside its unit.
plan = fb.Plan(ds, batch=4, shuffle=fb.Shuffle.NONE, units=fb.Segments(2.0))
b = first(plan)
print("segments units", b["unit"], "rows", b["row"], "starts", [round(s, 2) for s in b["start"]])

# UnitTable: your own units (video row, start, end in seconds).
table = fb.UnitTable(video=(3, 3, 5), start=(0.0, 2.0, 1.0), end=(1.0, 4.0, 1.5))
b = first(fb.Plan(ds, batch=3, shuffle=fb.Shuffle.NONE, units=table))
print("table    units", b["unit"], "rows", b["row"], "starts", [round(s, 2) for s in b["start"]])

# Multi-view evaluation: 2 clips x 3 crops per video, in video order, one video per batch.
wide = fb.Dataset("data/mixed_ds")
mv = fb.UnitTable.multiview(wide, clips=2, crops=3, frames=8, stride=2, short=64)
plan = fb.Plan(wide, batch=6, shuffle=fb.Shuffle.NONE, units=mv)
pipe = fb.Pipeline(plan).video(frames=8, stride=2, size=64, crop=fb.VideoCrop.UNITS).to_torch("cuda:0")
_, b = next(iter(pipe))
print("multiview", len(mv.video), "units; batch rows", b["row"])
print("  video 1 (192 x 96): clip starts", [round(float(s), 2) for s in mv.start[6:12]],
      "crop x0", [round(c[0]) for c in mv.box[6:12]])
