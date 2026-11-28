"""forebay: multi-view eval as units. fb.UnitTable.multiview(ds, clips, crops) builds a UnitTable of
clips x crops units per video, in video order (shuffle "none"); batch = a multiple of the views
per video keeps each video's views in one batch, and batch["view"] / batch["row"] group them."""
import forebay as fb

FRAMES, STRIDE, CLIPS, CROPS = 16, 4, 5, 3


def pipeline(uri: str, videos: int = 2, decode: fb.VideoDecode = fb.VideoDecode.NVDEC):
    ds = fb.Dataset(uri)
    units = fb.UnitTable.multiview(ds, clips=CLIPS, crops=CROPS, frames=FRAMES, stride=STRIDE, short=224)
    plan = fb.Plan(ds, batch=videos * CLIPS * CROPS, shuffle=fb.Shuffle.NONE, units=units)
    return fb.Pipeline(plan).video(frames=FRAMES, stride=STRIDE, size=224, crop=fb.VideoCrop.UNITS, decode=decode)
