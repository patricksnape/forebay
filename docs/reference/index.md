# API reference

This section describes Forebay's classes, functions and options. To learn how they fit
together, start with [Read your first batch](../getting-started/first-pipeline.md).

Everything here is available after `import forebay`. Most programs need three classes.

| Class | What it decides |
|---|---|
| [`Dataset`][forebay.Dataset] | Where the data is |
| [`Plan`][forebay.Plan] | Which samples each step gets |
| [`Pipeline`][forebay.Pipeline] | How to decode, transform and deliver them |

## Find a page

| Page | Look here for |
|---|---|
| [Pipeline](pipeline.md) | sources that read columns, adding transforms, choosing an output, iterating and resuming |
| [Data](data.md) | indexing existing files, ingesting them as new datasets, writing new data, annotations |
| [Plan and sampling](plan.md) | units (what one sample is), buckets and budgets, shuffling, weights and batch rules |
| [Transforms](augment.md) | resizing, augmentation, Mixup, Mosaic and heatmaps |
| [Text](text.md) | the tokenizer, and changes to captions |
| [Priming and tuning](priming.md) | rewriting a dataset for speed, and settings for threads, memory and IO |
| [SQL](sql.md) | queries over a dataset's columns or a plan |
| [Diagnostics](diagnostics.md) | reports on batches, memory, plans and speed |
| [Options](options.md) | every enum, such as `forebay.Jpeg` |
| [Kernels](kernels.md) | your own Triton kernels, and reproducible random numbers |
| [Native types](native.md) | the tensors that `to_dlpack` delivers |
| [Command line](cli.md) | the `forebay` command |

You can read the same text in Python, for example with `help(forebay.Image)`.
