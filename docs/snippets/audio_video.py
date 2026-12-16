import itertools

import forebay

# 16 fps video with a 16 kHz AAC track.
ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
plan = forebay.Plan(ds, global_batch_size=2, seed=0)

# Each clip gets the audio of its own window, sample-accurate. With `stride`,
# give its length.
pipe = (
    forebay.Pipeline(plan)
    .video(frames=8, stride=2)
    .transform(forebay.Resize((32, 32)))
    .audio(rate=16000, seconds=1.0)
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 1):
    print(
        "video",
        tuple(b["video"].shape),
        "audio",
        tuple(b["audio"].shape),
        b["audio"].dtype,
    )

# Without `stride` the window is frames / fps. Here the audio is resampled to 8
# kHz in two channels.
pipe = (
    forebay.Pipeline(plan)
    .video(frames=8, fps=8)
    .transform(forebay.Resize((32, 32)))
    .audio(rate=8000, mono=False)
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 1):
    print("audio", tuple(b["audio"].shape))
