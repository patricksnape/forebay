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


def buckets(
    ds: forebay.Dataset, repo: str, size_bucket: str = "fasttalk-720"
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """The bucket shapes `(frames, height, width)` and each video's bucket: the
    one TalkVerse picks from its aspect."""
    import reference as R

    a = ds.sql("SELECT width, height FROM labels ORDER BY _row")
    shapes, idx = [], []
    for r in a:
        th, tw = R.bucket_hw(
            int(r["width"]), int(r["height"]), repo, size_bucket
        )
        if (FRAMES, th, tw) not in shapes:
            shapes.append((FRAMES, th, tw))
        idx.append(shapes.index((FRAMES, th, tw)))
    return shapes, idx


def annotate_clips(
    uri: str, repo: str, size_bucket: str = "fasttalk-720"
) -> str:
    """Write the annotation set of the spans clips are drawn from, once, and
    return its name.

    Each video long enough for a clip has one span, its frames 0 .. frames - 40
    (clips start at frame 0 .. frames - 145 - 40: TalkVerse keeps 40 frames free
    after the clip; shorter videos are left out, as TalkVerse skips them), with
    its crop box: the centred region of its bucket's aspect (TalkVerse scales to
    cover, then centre-crops). The set is a new version of the dataset's
    manifest; the videos are not touched."""
    import reference as R

    name = f"clips-{size_bucket}"
    ds = forebay.Dataset(uri)
    if name in forebay.attributes(ds).intervals:
        return name
    a = ds.sql("SELECT _row, width, height, frames FROM labels ORDER BY _row")
    keys = forebay.row_keys(ds)
    t: dict[str, list] = {
        k: [] for k in ("key", "t0", "t1", *forebay.units.box_columns("box"))
    }
    for r in a:
        w, h, n = int(r["width"]), int(r["height"]), int(r["frames"])
        if n - FRAMES - MARGIN < 0:
            continue
        th, tw = R.bucket_hw(w, h, repo, size_bucket)
        s = max(tw / w, th / h)
        bw, bh = tw / s, th / s
        box = ((w - bw) / 2, (h - bh) / 2, (w + bw) / 2, (h + bh) / 2)
        t["key"].append(keys[int(r["_row"])])
        t["t0"].append(0.0)
        t["t1"].append((n - MARGIN) / FPS)  # (the clip ends by frames - 40)
        for c, v in zip(forebay.units.box_columns("box"), box):
            t[c].append(v)
    ann = forebay.annotations.annotate(ds, name)
    ann.from_table(t, on="key", start="t0", end="t1")
    ann.commit()
    return name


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
    spans = annotate_clips(uri, repo, size_bucket)
    ds = forebay.Dataset(uri)
    shapes, idx = buckets(ds, repo, size_bucket)
    plan = forebay.Plan(
        ds,
        global_batch_size=batch,
        seed=seed,
        units=forebay.Clips(frames=FRAMES, fps=FPS, within=spans),
        batching=forebay.Buckets(sizes=shapes, of=idx),
    )
    pipe = forebay.Pipeline(
        plan,
        forebay.Video(
            decode=decode,
            audio=forebay.ClipAudio(
                rate=16000, mono=True, seconds=(FRAMES - 1) / FPS
            ),
        ),
        forebay.Tensor(
            "context",
            dtype=forebay.DType.BFLOAT16,
            shape=(None, DIM),
            pad=MAX_TOKENS,
        ),
    ).transform(forebay.CropBox("box"))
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
