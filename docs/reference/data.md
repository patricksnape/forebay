# Data

A dataset is a directory with a [manifest](../concepts/manifest.md), which records where
each sample is stored. Open one with [`forebay.Dataset`][forebay.Dataset]. There are three
ways to make one.

| You want to | Use |
|---|---|
| Read files where they are | [`forebay.index`](#forebay.index) |
| Copy existing data into a new dataset | [`forebay.ingest`](#forebay.ingest) |
| Write samples from your own code | [`forebay.writer`](#forebay.writer) |

[Getting data in](../guides/ingest.md) helps you choose.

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

::: forebay.index.IMAGE_FOLDER
    options:
      heading_level: 3

::: forebay.index.PARENT
    options:
      heading_level: 3

::: forebay.index.shards
    options:
      heading_level: 3

::: forebay.index.lance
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

::: forebay.index.zarr
    options:
      heading_level: 3

::: forebay.index.Indexed
    options:
      heading_level: 3

::: forebay.index.union
    options:
      heading_level: 3

## Write existing data as a new dataset { #forebay.ingest }

::: forebay.ingest
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: forebay.ingest.images
    options:
      heading_level: 3

::: forebay.ingest.video
    options:
      heading_level: 3

::: forebay.ingest.tensors
    options:
      heading_level: 3

::: forebay.ingest.parquet
    options:
      heading_level: 3

::: forebay.ingest.volumes
    options:
      heading_level: 3

::: forebay.ingest.msd_cases
    options:
      heading_level: 3

::: forebay.ingest.tokenize
    options:
      heading_level: 3

::: forebay.ingest.Chat
    options:
      heading_level: 3

::: forebay.ingest.Preference
    options:
      heading_level: 3

::: forebay.ingest.from_loader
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

## Annotate rows

Annotations add columns to a dataset without changing its data. A plan can filter and
weight rows by them. It can also take its samples from their spans and regions, with
`Clips(within=)` and `Rows(within=)`. See the [Annotations
guide](../guides/annotations.md).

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

The *kind* of a column says how to decode its bytes, and whether it follows the crops and
flips of an image. Forebay infers kinds from file extensions. An extension cannot say that
a PNG is a mask, so set the kind yourself for masks, flow, boxes and similar data.

::: forebay.kinds.Kind
    options:
      heading_level: 3

::: forebay.kinds.kinds
    options:
      heading_level: 3

::: forebay.kinds.set_kinds
    options:
      heading_level: 3
