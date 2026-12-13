# Pipeline

Construct a pipeline with `forebay.Pipeline(plan)`, add the columns you want to read and choose an
output library. For a complete example, see [Read your first batch](../getting-started/first-pipeline.md).

::: forebay.Pipeline
    options:
      members: false
      show_signature: false

## Read source columns

::: forebay.Pipeline.image
    options:
      heading_level: 3

::: forebay.Pipeline.video
    options:
      heading_level: 3

::: forebay.Pipeline.audio
    options:
      heading_level: 3

::: forebay.Pipeline.tensor
    options:
      heading_level: 3

::: forebay.Pipeline.tokens
    options:
      heading_level: 3

::: forebay.Documents
    options:
      heading_level: 3

::: forebay.FIM
    options:
      heading_level: 3

::: forebay.DocumentPacking
    options:
      heading_level: 3

::: forebay.DocumentOrder
    options:
      heading_level: 3

::: forebay.Pipeline.patches
    options:
      heading_level: 3

::: forebay.Pipeline.python
    options:
      heading_level: 3

::: forebay.python_stage.Worker
    options:
      heading_level: 3

::: forebay.Pipeline.raw_bytes
    options:
      heading_level: 3

::: forebay.Pipeline.lane
    options:
      heading_level: 3

::: forebay.Decoder
    options:
      heading_level: 3

::: forebay._decode.DecoderOutput
    options:
      heading_level: 3

::: forebay.Pipeline.windows
    options:
      heading_level: 3

## Add attributes and transforms

::: forebay.Pipeline.fields
    options:
      heading_level: 3

::: forebay.Pipeline.attributes
    options:
      heading_level: 3

::: forebay.Pipeline.unit_attributes
    options:
      heading_level: 3

options:
      heading_level: 3

::: forebay.Pipeline.transform
    options:
      heading_level: 3

::: forebay.Pipeline.offsets
    options:
      heading_level: 3

::: forebay.Pipeline.mosaic
    options:
      heading_level: 3

::: forebay.Pipeline.heatmaps
    options:
      heading_level: 3

::: forebay.Pipeline.mixup
    options:
      heading_level: 3

::: forebay.Pipeline.text
    options:
      heading_level: 3

::: forebay.Pipeline.kernel
    options:
      heading_level: 3

::: forebay.Pipeline.map
    options:
      heading_level: 3

## Choose an output

::: forebay.Pipeline.to_numpy
    options:
      heading_level: 3

::: forebay.Pipeline.to_torch
    options:
      heading_level: 3

::: forebay.Pipeline.to_jax
    options:
      heading_level: 3

::: forebay.Pipeline.to_dlpack
    options:
      heading_level: 3

::: forebay.Pipeline.tuned
    options:
      heading_level: 3

## Iterate and resume

::: forebay.Pipeline.steps
    options:
      heading_level: 3

::: forebay.Pipeline.epoch
    options:
      heading_level: 3

::: forebay.Pipeline.epoch_bounds
    options:
      heading_level: 3

::: forebay.Pipeline.steps_per_epoch
    options:
      heading_level: 3

::: forebay.Pipeline.state_dict
    options:
      heading_level: 3

::: forebay.Pipeline.load_state_dict
    options:
      heading_level: 3

## Inspect a run

::: forebay.Pipeline.plan_view
    options:
      heading_level: 3

::: forebay.Pipeline.positions_of
    options:
      heading_level: 3

::: forebay.Pipeline.item_at
    options:
      heading_level: 3

::: forebay.Pipeline.batch_at
    options:
      heading_level: 3

::: forebay.Pipeline.resources
    options:
      heading_level: 3

::: forebay.Pipeline.token_budget
    options:
      heading_level: 3

::: forebay.Pipeline.check
    options:
      heading_level: 3

::: forebay.Pipeline.stats
    options:
      heading_level: 3

::: forebay.Pipeline.batch_schema
    options:
      heading_level: 3

::: forebay.Pipeline.explain
    options:
      heading_level: 3

::: forebay.Pipeline.diversity
    options:
      heading_level: 3

::: forebay.Pipeline.tradeoffs
    options:
      heading_level: 3

::: forebay.Pipeline.ceiling
    options:
      heading_level: 3

## Batch and sampling types

By default, iteration yields a step number and a dictionary. Each lane contributes its output
columns. The batch can also contain host metadata, including source row numbers and stream
positions. See [what a batch contains](../concepts/model.md#what-a-batch-contains) for the keys
and an example with shapes and dtypes. A list of PyTorch devices produces one dictionary per device.
A custom Python collator can return its own batch type.

::: forebay.Batch

::: forebay.ResumeState

::: forebay.Epochs

::: forebay.data_parallel

::: forebay.Budget

::: forebay.sizing.short_edge_sizes

## Batch keys

::: forebay.keys
    options:
      heading_level: 3
      members: true
