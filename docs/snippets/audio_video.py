import itertools

import forebay

# 16 fps video with a 16 kHz AAC track.
ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
# Each clip gets the audio of its own window, sample-accurate. With `stride`,
# give its length.
plan = forebay.Plan(
    ds, global_batch_size=2, seed=0, units=forebay.Clips(frames=8, stride=2)
)
pipe = (
    forebay.Pipeline(
        plan, forebay.Video(audio=forebay.ClipAudio(rate=16000, seconds=1.0))
    )
    .transform(forebay.Resize((32, 32)))
    .to_torch("cpu")
)
for step, b in itertools.islice(pipe.steps(), 1):
    print(
        "video",
        tuple(b["video"].shape),
        "audio",
        tuple(b["audio"].shape),
        b["audio"].dtype,
    )

# Without `stride` the window is frames / fps. Here the audio is resampled to 8
# kHz in two channels.
plan = forebay.Plan(
    ds, global_batch_size=2, seed=0, units=forebay.Clips(frames=8, fps=8)
)
pipe = (
    forebay.Pipeline(
        plan, forebay.Video(audio=forebay.ClipAudio(rate=8000, mono=False))
    )
    .transform(forebay.Resize((32, 32)))
    .to_torch("cpu")
)
for step, b in itertools.islice(pipe.steps(), 1):
    print("audio", tuple(b["audio"].shape))
