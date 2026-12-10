# Transforms

The transforms [`Pipeline.transform`][forebay.Pipeline.transform] takes, in the order a chain uses them. The
sizing transforms open a chain over images; [`forebay.sizing`](#forebay.sizing) lists the chains the image
decoder runs.

::: forebay.sizing
    options:
      members: false

::: forebay.Resize

::: forebay.CenterCrop

::: forebay.RandomResizedCrop

::: forebay.ResizeShortestEdge

::: forebay.HFlip

::: forebay.VFlip

::: forebay.RandomScaleCrop

::: forebay.RandomAffine

::: forebay.ColorJitter

::: forebay.RandomGrayscale

::: forebay.RandomGamma

::: forebay.GaussianBlur

::: forebay.BoxBlur

::: forebay.RandomNoise

::: forebay.Normalize

::: forebay.RandomErasing

::: forebay.Occlude

::: forebay.RandAugment

::: forebay.Mixup

::: forebay.Mosaic

::: forebay.Heatmaps

::: forebay.Clips

::: forebay.Pixels

::: forebay.ClipUnits

::: forebay.ClipExtra


::: forebay.geometric.crop_points

::: forebay.geometric.crop_boxes

::: forebay.geometric.crop_intrinsics
