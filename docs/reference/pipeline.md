# Pipeline

Construct a pipeline with `forebay.Pipeline(plan, *sources)`: the plan says which samples each step gets, and each
source reads one column of them. Then add transforms and choose an output library. For a complete example, see
[Read your first batch](../getting-started/first-pipeline.md).

::: forebay.Pipeline
    options:
      members: false
      show_signature: false

## Sources { #forebay.sources }

::: forebay.sources
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: forebay.Image
    options:
      heading_level: 3

::: forebay.Tiles
    options:
      heading_level: 3

::: forebay.Video
    options:
      heading_level: 3

::: forebay.ClipAudio
    options:
      heading_level: 3

::: forebay.Audio
    options:
      heading_level: 3

::: forebay.Tokens
    options:
      heading_level: 3

::: forebay.Documents
    options:
      heading_level: 3

::: forebay.FIM
    options:
      heading_level: 3

::: forebay.Text
    options:
      heading_level: 3

::: forebay.Tensor
    options:
      heading_level: 3

::: forebay.Decoder
    options:
      heading_level: 3

::: forebay._decode.DecoderOutput
    options:
      heading_level: 3

::: forebay.Fields
    options:
      heading_level: 3

::: forebay.RowOffsets
    options:
      heading_level: 3

::: forebay.RowAt
    options:
      heading_level: 3

::: forebay.Bytes
    options:
      heading_level: 3

::: forebay.Python
    options:
      heading_level: 3

::: forebay.python_stage.Sample
    options:
      heading_level: 3
      show_if_no_docstring: true

::: forebay.python_stage.Worker
    options:
      heading_level: 3


## Transforms and stages

::: forebay.Pipeline.transform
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

::: forebay.Pipeline.kernel
    options:
      heading_level: 3

::: forebay.Pipeline.map
    options:
      heading_level: 3

::: forebay.Target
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

An epoch's number of steps and samples, and the steps it spans, are the plan's: [`Plan.steps`][forebay.Plan.steps],
[`Plan.samples`][forebay.Plan.samples] and [`Plan.epoch_bounds`][forebay.Plan.epoch_bounds].

::: forebay.Pipeline.steps
    options:
      heading_level: 3

::: forebay.Pipeline.epoch
    options:
      heading_level: 3

::: forebay.Pipeline.state_dict
    options:
      heading_level: 3

::: forebay.Pipeline.load_state_dict
    options:
      heading_level: 3

## Inspect a run

To list a plan's samples before reading any data, use [`Plan.view`][forebay.Plan.view]; to see what this
pipeline's sources read for them, use [`Pipeline.view`][forebay.Pipeline.view].

::: forebay.Pipeline.view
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

::: forebay.Pipeline.failed_samples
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

By default, iteration yields a step number and a dictionary. Each source contributes its output
columns. The batch can also contain host metadata, including source row numbers and stream
positions. See [what a batch contains](../concepts/model.md#what-a-batch-contains) for the keys
and an example with shapes and dtypes. A list of PyTorch devices produces one dictionary per device.
A custom Python collator can return its own batch type.

::: forebay.Batch

::: forebay.ResumeState

::: forebay.Epochs

::: forebay.data_parallel

::: forebay.sizing.short_edge_sizes

## Batch keys

::: forebay.keys
    options:
      heading_level: 3
      members: true
