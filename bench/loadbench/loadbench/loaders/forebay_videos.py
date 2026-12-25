"""forebay video clips through fb.Pipeline: (uint8 [B, T, 3, H, W] on the GPU, labels on the GPU).

The pipeline of the last run is kept in `LAST` so the harness can record `pipe.explain()` with the
result (see run.py: a loader module's `after(record)` hook).
"""

LAST = {}


def forebay(uri: str, batch: int = 16, frames: int = 16, stride: int = 4, size: int = 224, kind: str = "manifest",
            align: str = "random", sessions: int = 3, endpoint: str | None = None, segments: float | None = None,
            cold_index: bool = False, lookahead: int = 32,
            decode: str = "nvdec", cpu_threads: int | None = None, buckets: list | None = None):
    import forebay as fb

    src = fb.Dataset(uri, endpoint=endpoint, kind=fb.SourceKind(kind))
    clips = fb.Clips(frames=frames, stride=stride, at=fb.Keyframe() if align == "keyframe" else fb.Anywhere(),
                     tile=fb.Tile(segments) if segments else None)
    batching = fb.Buckets(sizes=[tuple(b) for b in buckets]) if buckets else None
    plan = fb.Plan(src, global_batch_size=batch, units=clips, batching=batching)
    video = fb.Pipeline(plan, fb.Video(decode=fb.VideoDecode(decode)), fb.Fields("label"))
    pipe = (video.transform(fb.Resize(None if buckets else (size, size)))
            .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(lookahead=lookahead), video=fb.tuning.Video(sessions=sessions, cpu_decoders=cpu_threads))))
    if cold_index:
        import shutil, os
        shutil.rmtree(os.path.expanduser("~/.cache/forebay/index"), ignore_errors=True)
    LAST["pipe"] = pipe
    for _, b in pipe.steps():
        yield b["video"], b["label"]


def after(rec):
    pipe = LAST.get("pipe")
    if pipe is not None:
        rec["explain"] = pipe.explain().as_dict()
        rec["counters"] = {k: v for lane in pipe._state["stats"]["lanes"] for k, v in lane.counters().items()}
