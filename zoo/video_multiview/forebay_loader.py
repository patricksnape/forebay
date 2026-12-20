"""mmaction2's test-time multi-view sampling for video, loaded with forebay.

`forebay.Clips(per_row=, align=forebay.Align.EVEN, views=forebay.ThreeCrop())`
makes clips x crops samples per video, in video order. The plan does not shuffle, and its batch is a multiple of the views per
video, so each batch holds whole videos. `batch["view"]` and `batch["row"]`
group each video's views.
"""

import forebay

FRAMES, STRIDE, CLIPS, CROPS = 16, 4, 5, 3


def pipeline(
    uri: str,
    videos: int = 2,
    decode: forebay.VideoDecode = forebay.VideoDecode.NVDEC,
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
            views=forebay.ThreeCrop(224),
        ),
    )
    return forebay.Pipeline(plan, forebay.Video(decode=decode)).transform(
        forebay.Resize((224, 224))
    )
