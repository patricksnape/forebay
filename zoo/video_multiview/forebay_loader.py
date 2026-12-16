"""mmaction2's test-time multi-view sampling for video, loaded with forebay.

`forebay.UnitTable.multiview` makes clips x crops units per video, in video
order. The plan does not shuffle, and its batch is a multiple of the views per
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
    ds = forebay.Dataset(uri)
    units = forebay.UnitTable.multiview(
        ds, clips=CLIPS, crops=CROPS, frames=FRAMES, stride=STRIDE, short=224
    )
    plan = forebay.Plan(
        ds,
        global_batch_size=videos * CLIPS * CROPS,
        shuffle=forebay.Shuffle.NONE,
        units=units,
    )
    return (
        forebay.Pipeline(plan)
        .video(
            frames=FRAMES,
            stride=STRIDE,
            crop=forebay.VideoCrop.UNITS,
            decode=decode,
        )
        .transform(forebay.Resize((224, 224)))
    )
