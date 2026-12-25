# Pipeline

A pipeline turns a plan into batches. You build one in three steps.

1. Construct it with `forebay.Pipeline(plan, *sources)`. The plan says which samples each
   step gets, and each source reads one column of them.
2. Add [transforms and stages](#transforms-and-stages), if you need any.
3. [Choose an output](#choose-an-output), such as `to_torch`, and iterate.

[Read your first batch](../getting-started/first-pipeline.md) has a complete example.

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

Each method returns a new pipeline with one more stage. Stages run in the order you add
them.

::: forebay.Pipeline.transform
    options:
      heading_level: 3

::: forebay.Pipeline.mosaic
    options:
      heading_level: 3

::: forebay.Pipeline.heatmaps
    options:
      heading_level: 3

::: forebay.Pipeline.block_masks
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

These methods choose the library whose arrays you get, and the device.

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

To find out how long an epoch is, ask the plan. [`Plan.steps`][forebay.Plan.steps] and
[`Plan.samples`][forebay.Plan.samples] count its steps and samples, and
[`Plan.epoch_bounds`][forebay.Plan.epoch_bounds] gives the steps it spans.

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

You can look at a run before, during and after it. [`Plan.view`][forebay.Plan.view] lists
the samples of a plan before any data is read. [`Pipeline.view`][forebay.Pipeline.view]
also shows what the sources of this pipeline read for them. [Diagnostics](diagnostics.md)
describes the objects that these methods return.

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

By default, iteration yields a step number and a dictionary. Each source adds its output
columns to the dictionary. It can also hold metadata on the host, such as the row numbers
and stream positions of the samples. [What a batch
contains](../concepts/model.md#what-a-batch-contains) lists the keys, with an example of
their shapes and dtypes.

Two cases differ. If you pass a list of PyTorch devices, you get one dictionary per
device. If you pass a collate function of your own to `forebay.Python`, you get the type
it returns.

::: forebay.Batch

::: forebay.types.ResumeState

::: forebay.Epochs

::: forebay.data_parallel

::: forebay.sizing.short_edge_sizes

## Batch keys

Use these names and functions in place of strings to look up the entries of a batch.

::: forebay.keys
    options:
      heading_level: 3
      members: true
