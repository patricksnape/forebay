"""forebay: Sintel image pairs + flow; RAFT's spatial augmentation (geometric) and photometric
augmentation (ColorJitter with asymmetric=0.2, Occlude on img2), flow through the same geometry."""
import forebay as fb

JITTER = fb.ColorJitter(0.4, 0.4, 0.4, 0.5 / 3.14, asymmetric=0.2, random_order=True)
ERASER = fb.Occlude(p=0.5, count=(1, 2), size=(50, 100), columns=("img2",))
GEO = (fb.RandomScaleCrop((368, 768), scale=(-0.2, 0.6)), fb.HFlip(0.5), fb.VFlip(0.1))


def pipeline(uri: str, batch: int = 4, seed: int = 0, photometric: bool = True):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=batch, seed=seed))
         .image(column="img1", size=(436, 1024), crop=fb.Crop.NONE).image(column="img2", size=(436, 1024), crop=fb.Crop.NONE)
         .tensor("flow", fb.DType.FLOAT32, (436, 1024, 2)))
    ops = GEO + ((JITTER, ERASER) if photometric else ())
    return p.augment(*ops, columns=("img1", "img2"), targets={"img1": fb.Role.IMAGE, "img2": fb.Role.IMAGE, "flow": fb.Role.VECTOR_FIELD})
