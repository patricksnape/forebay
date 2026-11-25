"""forebay: RepeatFactor over the image's LVIS categories (tags: max over them, as detectron2),
Homogeneous over orientation (AspectRatioGroupedDataset), on a window plan."""
import forebay as fb


def pipeline(uri: str, batch: int, thresh: float = 0.001, seed: int = 0):
    plan = fb.Plan(fb.Dataset(uri), batch=batch, seed=seed, weights=fb.RepeatFactor("cats", thresh=thresh),
                   rule=fb.Homogeneous("orient"), window=fb.Window(reuse=8, pool_mb=128, block_mb=8))
    return fb.Pipeline(plan).image(size=(512, 512), crop="none")


def train_pipeline(uri: str, batch: int, thresh: float = 0.001, seed: int = 0):
    """detectron2's train input on top: ResizeShortestEdge((640..800 step 32), max_size 1333) + flip,
    each batch padded to its largest image rounded up to 32 (batch["image_size"]: each (h, w))."""
    plan = fb.Plan(fb.Dataset(uri), batch=batch, seed=seed, weights=fb.RepeatFactor("cats", thresh=thresh),
                   rule=fb.Homogeneous("orient"), window=fb.Window(reuse=8, pool_mb=128, block_mb=8))
    return fb.Pipeline(plan).image(crop="short_edge", short_edge=tuple(range(640, 801, 32)), max_size=1333,
                                   size_divisibility=32, flip=True)
