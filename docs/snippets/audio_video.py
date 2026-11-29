import itertools

import forebay

ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)   # 16 fps video with a 16 kHz AAC track
plan = forebay.Plan(ds, batch=2, seed=0)

# Audio for each clip: the clip's own window, sample-accurate. With stride the window length must be given.
pipe = (forebay.Pipeline(plan).video(frames=8, stride=2, size=32).audio(rate=16000, seconds=1.0).to_torch("cuda:0"))
for step, b in itertools.islice(pipe, 1):
    print("video", tuple(b["video"].shape), "audio", tuple(b["audio"].shape), b["audio"].dtype)

# Without stride the window is frames / fps; resample to 8 kHz, keep two channels.
pipe = forebay.Pipeline(plan).video(frames=8, fps=8, size=32).audio(rate=8000, mono=False).to_torch("cuda:0")
for step, b in itertools.islice(pipe, 1):
    print("audio", tuple(b["audio"].shape))
