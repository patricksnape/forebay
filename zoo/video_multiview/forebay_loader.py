"""mmaction2's test-time multi-view sampling for video, loaded with forebay.

`forebay.Clips(per_row=, align=forebay.Align.EVEN, views=forebay.ThreeViews())`
makes clips x crops samples per video, in video order. The plan does not shuffle, and its batch is a multiple of the views per
video, so each batch holds whole videos. `batch["view"]` and `batch["row"]`
group each video's views.

The three crops of a clip show the same frames. The decoded pool keeps a clip's
frames in GPU memory, so they are decoded once and cropped three times. NVDEC
and CPU decoders work side by side.
"""

import forebay

FRAMES, STRIDE, CLIPS, CROPS = 16, 4, 5, 3
# VRAM for the decoded clips: about 4.4 MB per clip of 16 frames at 320p.
POOL_MB = 256


def pipeline(
    uri: str,
    videos: int = 2,
    decode: forebay.VideoDecode = forebay.VideoDecode.AUTO,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=videos * CLIPS * CROPS,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.Clips(
            frames=FRAMES,
            stride=STRIDE,
            per_row=CLIPS,
            align=forebay.Align.EVEN,
            views=forebay.ThreeViews(224),
        ),
    )
    return (
        forebay.Pipeline(plan, forebay.Video(decode=decode))
        .transform(forebay.Resize((224, 224)))
        .tuned(forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=POOL_MB)))
    )
