"""forebay: multi-view eval as units. forebay.UnitTable.multiview(ds, clips, crops) builds a UnitTable of
clips x crops units per video, in video order (shuffle "none"); batch = a multiple of the views
per video keeps each video's views in one batch, and batch["view"] / batch["row"] group them."""
import forebay

FRAMES, STRIDE, CLIPS, CROPS = 16, 4, 5, 3


def pipeline(uri: str, videos: int = 2, decode: forebay.VideoDecode = forebay.VideoDecode.NVDEC):
    ds = forebay.Dataset(uri)
    units = forebay.UnitTable.multiview(ds, clips=CLIPS, crops=CROPS, frames=FRAMES, stride=STRIDE, short=224)
    plan = forebay.Plan(ds, batch=videos * CLIPS * CROPS, shuffle=forebay.Shuffle.NONE, units=units)
    return forebay.Pipeline(plan).video(frames=FRAMES, stride=STRIDE, size=224, crop=forebay.VideoCrop.UNITS, decode=decode)
