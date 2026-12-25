"""RAFT's optical-flow training input on Sintel, loaded with forebay.

Each sample is an image pair with its flow. `.transform` applies RAFT's spatial
augmentation and, optionally, its photometric augmentation, and moves the flow
through the same geometry as the images.
"""

import forebay

# RAFT's photometric augmentation: colour jitter that sometimes draws separately
# for the two images (RAFT's asymmetric colour augmentation), and an eraser on
# the second image only.
JITTER = forebay.ColorJitter(
    0.4, 0.4, 0.4, 0.5 / 3.14, asymmetric=0.2, random_order=True
)
ERASER = forebay.Occlude(p=0.5, count=(1, 2), size=(50, 100), columns=("img2",))
# RAFT's spatial augmentation. Its scales and stretches are exponents of 2.
GEO = (
    forebay.RandomScale(
        (2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8
    ),
    forebay.HFlip(0.5),
    forebay.VFlip(0.1),
    forebay.RandomCrop((368, 768)),
)


def pipeline(
    uri: str, batch: int = 4, seed: int = 0, photometric: bool = True
) -> forebay.Pipeline:
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(uri), global_batch_size=batch, seed=seed),
        forebay.Image("img1"),
        forebay.Image("img2"),
        forebay.Tensor(
            "flow",
            dtype=forebay.DType.FLOAT32,
            shape=(436, 1024, 2),
            role=forebay.Role.VECTOR_FIELD,
            belongs_to="img1",
        ),
    ).transform(forebay.Resize((436, 1024)), columns=["img1", "img2"])
    ops = GEO + ((JITTER, ERASER) if photometric else ())
    return p.transform(*ops, columns=("img1", "img2"))
