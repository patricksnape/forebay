import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import forebay

annot = np.load("data/shapes/annot.npz")
dev = "cuda:0"


class Annotations:
    """Map stage: attach each sample's mask, box and points (by dataset row) as
    GPU columns."""

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows = b["row"]
        return {
            **b,
            "mask": torch.from_numpy(annot["masks"][rows]).to(dev),
            "boxes": torch.from_numpy(annot["boxes"][rows])[:, None].to(dev),
            "points": torch.from_numpy(annot["points"][rows]).to(dev),
        }


class MosaicBoxes:
    """Map stage: attach each image's boxes and classes, in the resized image's
    pixels.

    Here the image is not resized."""

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows = b["row"]
        return {
            **b,
            "boxes": [
                torch.from_numpy(annot["boxes"][r])[None].to(dev) for r in rows
            ],
            "cls": [torch.tensor([annot["cls"][r]], device=dev) for r in rows],
        }


plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=8,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
# Decode only: 128x128 uint8 images.
plain = forebay.Pipeline(
    plan, forebay.Image(), forebay.Fields("label")
).transform(forebay.Resize((128, 128)))
targets = {
    "mask": forebay.Target(forebay.Role.MASK, belongs_to="image"),
    "boxes": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
    "points": forebay.Target(forebay.Role.POINTS, belongs_to="image"),
}
ROWS = {
    "original": plain,
    "RandomScale\nRandomCrop": plain.map(
        Annotations(), targets=targets
    ).transform(
        forebay.RandomScale((1.0, 1.25)),
        forebay.HFlip(0.5),
        forebay.RandomCrop(96),
    ),
    "RandomAffine": plain.transform(
        forebay.RandomAffine(
            degrees=25,
            translate=(0.1, 0.1),
            scale=(0.8, 1.2),
            fill=(128, 128, 128),
        )
    ),
    "ColorJitter\nGrayscale": plain.transform(
        forebay.ColorJitter(0.5, 0.5, 0.5, 0.1), forebay.RandomGrayscale(0.25)
    ),
    "RandAugment": plain.transform(
        forebay.RandAugment(m=9, n=2, mstd=0.5, p=1.0)
    ),
    "Blur\nNoise": plain.transform(
        forebay.GaussianBlur(9, sigma=(1.0, 3.0), p=0.5),
        forebay.RandomNoise((0.2, 0.5), p=0.5),
    ),
    "RandomErasing\nOcclude": plain.transform(
        forebay.RandomErasing(0.5, mode=forebay.EraseMode.RAND),
        forebay.Occlude(0.5, count=(1, 1), size=(20, 40)),
    ),
    "Mixup /\nCutMix": plain.transform(dtype=torch.float32).mixup(
        forebay.Mixup(
            mode=forebay.MixupMode.PAIR, num_classes=4, label_smoothing=0.0
        )
    ),
    "Mosaic": (
        forebay.Pipeline(plan, forebay.Image())
        .transform(
            forebay.ResizeShortestEdge(128, max_size=128),
            forebay.Pad(multiple_of=128),
        )
        .map(
            MosaicBoxes(),
            targets={
                "boxes": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
                "cls": forebay.Target(belongs_to="boxes"),
            },
        )
        .mosaic(forebay.Mosaic(imgsz=128))
    ),
}

CELL, LABEL = 96, 116
font = ImageFont.load_default(size=11)
sheet = Image.new("RGB", (LABEL + 8 * CELL, len(ROWS) * CELL), "white")
for r, (name, pipe) in enumerate(ROWS.items()):
    _, b = next(pipe.to_torch(dev).steps())
    x = b["image"]
    x = (x.float() / (255 if x.dtype == torch.uint8 else 1)).clamp(0, 1)
    scale = CELL / x.shape[-1]
    for i in range(8):
        cell = Image.fromarray(
            (x[i].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        ).resize((CELL, CELL))
        d = ImageDraw.Draw(cell)
        if "mask" in b:  # the box and points followed the image through the ops
            x0, y0, x1, y1 = (v * scale for v in b["boxes"][i, 0].tolist())
            d.rectangle([x0, y0, x1, y1], outline=(255, 220, 0), width=2)
            for (px, py), c in zip(
                b["points"][i].tolist(), ((255, 0, 0), (0, 200, 0), (0, 0, 255))
            ):
                d.ellipse(
                    [
                        px * scale - 5,
                        py * scale - 5,
                        px * scale + 5,
                        py * scale + 5,
                    ],
                    outline=c,
                    width=2,
                )
        if name == "Mosaic":
            for bx in b["boxes"][i].tolist():
                d.rectangle(
                    [v * scale for v in bx], outline=(255, 220, 0), width=2
                )
        sheet.paste(cell, (LABEL + i * CELL, r * CELL))
    ImageDraw.Draw(sheet).multiline_text(
        (4, r * CELL + CELL // 2 - 12), name, fill="black", font=font
    )
    print(
        f"{name.replace(chr(10), ' '):24} {b['image'].dtype} {tuple(b['image'].shape)}"
        + (f" target {b['target'][1].tolist()}" if "target" in b else "")
    )
sheet.save("data/augment_grid.png")
