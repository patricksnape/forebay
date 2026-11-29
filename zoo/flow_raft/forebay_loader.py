"""forebay: Sintel image pairs + flow; RAFT's spatial augmentation (geometric) and photometric
augmentation (ColorJitter with asymmetric=0.2, Occlude on img2), flow through the same geometry."""
import forebay

JITTER = forebay.ColorJitter(0.4, 0.4, 0.4, 0.5 / 3.14, asymmetric=0.2, random_order=True)
ERASER = forebay.Occlude(p=0.5, count=(1, 2), size=(50, 100), columns=("img2",))
GEO = (forebay.RandomScaleCrop((368, 768), scale=(-0.2, 0.6)), forebay.HFlip(0.5), forebay.VFlip(0.1))


def pipeline(uri: str, batch: int = 4, seed: int = 0, photometric: bool = True):
    p = (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed))
         .image(column="img1", size=(436, 1024), crop=forebay.Crop.NONE).image(column="img2", size=(436, 1024), crop=forebay.Crop.NONE)
         .tensor("flow", forebay.DType.FLOAT32, (436, 1024, 2)))
    ops = GEO + ((JITTER, ERASER) if photometric else ())
    return p.augment(*ops, columns=("img1", "img2"), targets={"img1": forebay.Role.IMAGE, "img2": forebay.Role.IMAGE, "flow": forebay.Role.VECTOR_FIELD})
