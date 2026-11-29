"""forebay: patches(size 96^3, samples 4, pos 1, neg 1, intensity ScaleIntensityRange(-57, 164, 0, 1))
on a volume dataset ingested with image_threshold=-57 (stored HU), so background centres follow
MONAI's image_threshold."""
import forebay


def pipeline(uri: str, batch: int = 4, seed: int = 0):
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed))
            .patches(size=(96, 96, 96), samples=4, pos=1.0, neg=1.0, intensity=(-57.0, 164.0, 0.0, 1.0)))
