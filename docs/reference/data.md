# Data

A dataset is a directory with a manifest, which records where each sample is stored. Open one with
[`forebay.Dataset`][forebay.Dataset]. To make one, index files that you already have, or write new data.

## Open a dataset

::: forebay.Dataset
    options:
      heading_level: 3

::: forebay.Pack
    options:
      heading_level: 3

## Index existing data { #forebay.index }

::: forebay.index
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: forebay.index.files
    options:
      heading_level: 3

::: forebay.index.table
    options:
      heading_level: 3

::: forebay.index.File
    options:
      heading_level: 3

::: forebay.index.Template
    options:
      heading_level: 3

::: forebay.tools._template.IMAGE_FOLDER
    options:
      heading_level: 3

::: forebay.tools._template.PARENT
    options:
      heading_level: 3

::: forebay.index.shards
    options:
      heading_level: 3

::: forebay.index.tfrecord
    options:
      heading_level: 3

::: forebay.index.Bytes
    options:
      heading_level: 3

::: forebay.index.Str
    options:
      heading_level: 3

::: forebay.index.Int
    options:
      heading_level: 3

::: forebay.index.Float
    options:
      heading_level: 3

::: forebay.index.FloatList
    options:
      heading_level: 3

::: forebay.index.lines
    options:
      heading_level: 3

::: forebay.index.tokens
    options:
      heading_level: 3

::: forebay.index.TokenFormat
    options:
      heading_level: 3

::: forebay.index.tokenize
    options:
      heading_level: 3

::: forebay.index.Chat
    options:
      heading_level: 3

::: forebay.index.Preference
    options:
      heading_level: 3

::: forebay.index.zarr
    options:
      heading_level: 3

::: forebay.Window
    options:
      heading_level: 3

::: forebay.index.from_loader
    options:
      heading_level: 3

::: forebay.index.Indexed
    options:
      heading_level: 3

::: forebay.tools.union.union
    options:
      heading_level: 3

## Write new data { #forebay.writer }

::: forebay.writer
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: forebay.writer.Writer
    options:
      heading_level: 3

::: forebay.writer.write
    options:
      heading_level: 3

::: forebay.writer.Image
    options:
      heading_level: 3

::: forebay.writer.Video
    options:
      heading_level: 3

::: forebay.writer.Audio
    options:
      heading_level: 3

::: forebay.writer.Tensor
    options:
      heading_level: 3

::: forebay.writer.List
    options:
      heading_level: 3

::: forebay.writer.Category
    options:
      heading_level: 3

::: forebay.writer.Text
    options:
      heading_level: 3

::: forebay.writer.Blob
    options:
      heading_level: 3

::: forebay.writer.Volume
    options:
      heading_level: 3

::: forebay.writer.Tokens
    options:
      heading_level: 3

::: forebay.writer.LossMask
    options:
      heading_level: 3

::: forebay.writer.encode_blob
    options:
      heading_level: 3

::: forebay.writer.decode_blob
    options:
      heading_level: 3

::: forebay.writer.build_pack
    options:
      heading_level: 3

## Divide videos into units

By default, one sample of a video dataset is a clip from a whole video. Pass one of these as `Plan(units=)` to sample
scenes, annotated spans or windows of equal length instead.

::: forebay.Segments
    options:
      heading_level: 3

::: forebay.UnitTable
    options:
      heading_level: 3

::: forebay.Intervals
    options:
      heading_level: 3

::: forebay.TimeWindows
    options:
      heading_level: 3

## Annotate rows

Annotations add columns to a dataset without changing its data. Plans can filter and weight by them. See the
[Annotations guide](../guides/annotations.md).

::: forebay.annotations.annotate
    options:
      heading_level: 3

::: forebay.annotations.Annotator
    options:
      heading_level: 3

::: forebay.annotations.Category
    options:
      heading_level: 3

::: forebay.annotations.Numeric
    options:
      heading_level: 3

::: forebay.annotations.Tags
    options:
      heading_level: 3

::: forebay.attributes
    options:
      heading_level: 3

::: forebay.annotations.Attributes
    options:
      heading_level: 3

::: forebay.annotations.list_annotations
    options:
      heading_level: 3

::: forebay.row_keys
    options:
      heading_level: 3

::: forebay.source_rows
    options:
      heading_level: 3

## Column kinds { #forebay.kinds }

A column's kind says how to decode its bytes, and whether it follows an image's crops and flips. forebay infers kinds
from file extensions. Set them yourself for masks, flow, boxes and the like.

::: forebay.kinds.Kind
    options:
      heading_level: 3

::: forebay.kinds.kinds
    options:
      heading_level: 3

::: forebay.kinds.set_kinds
    options:
      heading_level: 3
