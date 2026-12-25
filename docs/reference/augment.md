# Transforms

Pass these to [`Pipeline.transform`][forebay.Pipeline.transform], in the order of this page. The
[Transforms guide](../guides/augment.md) shows what each one does to an image.

## Sizing { #forebay.sizing }

::: forebay.sizing
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: forebay.CropBox
    options:
      heading_level: 3

::: forebay.Resize
    options:
      heading_level: 3

::: forebay.CenterCrop
    options:
      heading_level: 3

::: forebay.RandomResizedCrop
    options:
      heading_level: 3

::: forebay.ResizeShortestEdge
    options:
      heading_level: 3

::: forebay.Pad
    options:
      heading_level: 3

## Geometric

These also move masks, boxes, points and flow with the image.

::: forebay.HFlip
    options:
      heading_level: 3

::: forebay.VFlip
    options:
      heading_level: 3

::: forebay.RandomScale
    options:
      heading_level: 3

::: forebay.RandomCrop
    options:
      heading_level: 3

::: forebay.RandomAffine
    options:
      heading_level: 3

::: forebay.RandAugment
    options:
      heading_level: 3

## Colour, blur and noise

::: forebay.ColorJitter
    options:
      heading_level: 3

::: forebay.RandomGrayscale
    options:
      heading_level: 3

::: forebay.RandomGamma
    options:
      heading_level: 3

::: forebay.GaussianBlur
    options:
      heading_level: 3

::: forebay.BoxBlur
    options:
      heading_level: 3

::: forebay.RandomSolarize
    options:
      heading_level: 3

::: forebay.RandomNoise
    options:
      heading_level: 3

::: forebay.Grayscale
    options:
      heading_level: 3

## Normalisation and erasing

::: forebay.Normalize
    options:
      heading_level: 3

::: forebay.RandomErasing
    options:
      heading_level: 3

::: forebay.Occlude
    options:
      heading_level: 3

## Stages over whole batches

These are not part of a `transform` chain. Each has its own method: [`mixup`][forebay.Pipeline.mixup],
[`mosaic`][forebay.Pipeline.mosaic], [`heatmaps`][forebay.Pipeline.heatmaps] and
[`block_masks`][forebay.Pipeline.block_masks].

::: forebay.Mixup
    options:
      heading_level: 3

::: forebay.Mosaic
    options:
      heading_level: 3

::: forebay.Heatmaps
    options:
      heading_level: 3

::: forebay.BlockMasks
    options:
      heading_level: 3

## Pixel types

Pass this as [`forebay.Image(pixels=)`][forebay.Image] to read other channels or data types than 8-bit RGB.

::: forebay.Pixels
    options:
      heading_level: 3

## Move your own annotations

Use these in a `.map` function, to apply a batch's crops and flips to data that Forebay did not read.

::: forebay.geometric.crop_points
    options:
      heading_level: 3

::: forebay.geometric.crop_boxes
    options:
      heading_level: 3

::: forebay.geometric.crop_intrinsics
    options:
      heading_level: 3
