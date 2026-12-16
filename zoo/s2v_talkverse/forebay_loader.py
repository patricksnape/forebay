"""TalkVerse's training input with forebay: 145-frame clips (73 motion context +
72) at 25 fps from a random start, each video resized to its aspect bucket
(cover, then centre crop), the clip's 16 kHz mono audio, the video's text
embedding, and a reference frame from the clip window.

TalkVerse's loader, per clip: decode every frame of the video to PIL, pick the
bucket from the first frame, resize and crop each kept frame, decode and
resample the whole audio track, slice the clip's audio, load the text embedding
from a `.pt`. forebay plans the clips up front and reads only each clip's frames
(decoded on the GPU), its audio window and its embedding, in one batch of ranged
reads.

The reference frame: TalkVerse draws it uniformly from the clip window (frames
start .. start + 145), which is one of the delivered frames; `reference_frames`
picks it on the GPU."""

import numpy as np
import torch

import forebay

FPS, FRAMES, MARGIN = 25, 73 + 72, 40
DIM, MAX_TOKENS = 4096, 512


def plan_inputs(
    ds: forebay.Dataset, repo: str, size_bucket: str = "fasttalk-720"
) -> tuple[
    list[tuple[int, int, int]],
    list[int],
    list[tuple[float, float, float, float]],
    forebay.UnitTable,
]:
    """Per video: (shape index, crop box) and the unit table of clip starts,
    with TalkVerse's rules.

    A video's bucket is the one TalkVerse picks from its aspect; its crop is the
    centred region of the bucket's aspect (TalkVerse scales to cover, then
    centre-crops). Clips start at frame 0 .. frames - 145 - 40 (TalkVerse keeps
    40 frames free after the clip); shorter videos are left out, as TalkVerse
    skips them."""
    import reference as R

    a = ds.sql("SELECT _row, width, height, frames FROM labels ORDER BY _row")
    shapes, idx, boxes, video, start, end = [], [], [], [], [], []
    for r in a:
        w, h, n = int(r["width"]), int(r["height"]), int(r["frames"])
        th, tw = R.bucket_hw(w, h, repo, size_bucket)
        if (FRAMES, th, tw) not in shapes:
            shapes.append((FRAMES, th, tw))
        idx.append(shapes.index((FRAMES, th, tw)))
        s = max(tw / w, th / h)
        bw, bh = tw / s, th / s
        boxes.append(((w - bw) / 2, (h - bh) / 2, (w + bw) / 2, (h + bh) / 2))
        if n - FRAMES - MARGIN >= 0:
            video.append(int(r["_row"]))
            start.append(0.0)
            end.append((n - MARGIN) / FPS)  # (the clip ends by frames - 40)
    units = forebay.UnitTable(
        video=tuple(video), start=tuple(start), end=tuple(end)
    )
    return shapes, idx, boxes, units


def pipeline(
    uri: str,
    repo: str,
    batch: int = 1,
    seed: int = 0,
    size_bucket: str = "fasttalk-720",
    decode: forebay.VideoDecode = forebay.VideoDecode.AUTO,
    tuning: forebay.Tuning | None = None,
) -> forebay.Pipeline:
    """Build batches of video, synchronized audio and caption embeddings for
    TalkVerse.

    A 145-frame clip at 720p occupies about 400 MB as uint8. To reduce decoder
    memory on a small GPU, select CPU decoding or limit NVDEC to one session
    with `forebay.tuning.Video(sessions=1)`."""
    ds = forebay.Dataset(uri)
    shapes, idx, boxes, units = plan_inputs(ds, repo, size_bucket)
    plan = forebay.Plan(ds, global_batch_size=batch, seed=seed, units=units)
    pipe = (
        forebay.Pipeline(plan)
        .video(
            frames=FRAMES,
            fps=FPS,
            buckets=shapes,
            bucket_of=idx,
            crop=boxes,
            decode=decode,
        )
        .audio(rate=16000, mono=True, seconds=(FRAMES - 1) / FPS)
        .tensor(
            "context", forebay.DType.BFLOAT16, (MAX_TOKENS, DIM), ragged=True
        )
    )
    return pipe.tuned(tuning) if tuning is not None else pipe


def reference_frames(
    batch: dict, generator: torch.Generator | None = None
) -> torch.Tensor:
    """One frame per clip, uniform over the clip window (TalkVerse's
    `input_image`): `[B, 3, H, W]`."""
    v = batch["video"]
    k = torch.randint(
        0, v.shape[1], (v.shape[0],), generator=generator, device="cpu"
    ).to(v.device)
    return v[torch.arange(v.shape[0], device=v.device), k]


def frame_starts(batch: dict) -> np.ndarray:
    """Each clip's first frame number (TalkVerse's random_start_frame): the
    source frame its first output frame shows."""
    return np.asarray(batch["frame"])[:, 0].astype(np.int64)
