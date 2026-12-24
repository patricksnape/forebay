# API reference

This section describes Forebay's classes, functions and options. To learn how they fit
together, start with [Read your first batch](../getting-started/first-pipeline.md).

Everything here is available after `import forebay`. Most programs need three classes.

| Class | What it decides |
|---|---|
| [`Dataset`][forebay.Dataset] | Where the data is |
| [`Plan`][forebay.Plan] | Which samples each step gets |
| [`Pipeline`][forebay.Pipeline] | How to decode, transform and deliver them |

These classes, and what you pass to them, are directly under `forebay`. Names for more special jobs are in a
module of their own, such as `forebay.writer` or `forebay.kernel`.

## Find what you need

| To | Use | Page |
|---|---|---|
| **Read** images, video, audio, text, tokens or tensors | [`Image`][forebay.Image], [`Video`][forebay.Video], [`Audio`][forebay.Audio], [`Text`][forebay.Text], [`Tokens`][forebay.Tokens], [`Tensor`][forebay.Tensor], [`Fields`][forebay.Fields] | [Pipeline](pipeline.md) |
| **Sample** clips, crops, documents or weighted mixtures | [`Clips`][forebay.Clips], [`TokenWindows`][forebay.TokenWindows], [`Shuffle`][forebay.options.Shuffle], [`Balance`][forebay.Balance], [`Mixture`][forebay.Mixture] | [Plan and sampling](plan.md) |
| **Transform** images and their targets | [`RandomResizedCrop`][forebay.RandomResizedCrop], [`HFlip`][forebay.HFlip], [`ColorJitter`][forebay.ColorJitter], [`Normalize`][forebay.Normalize], [`Mixup`][forebay.Mixup] | [Transforms](augment.md) |
| **Change text** and tokenize it | [`Tokenizer`][forebay.text.Tokenizer] | [Text](text.md) |
| **Train** and resume | [`epoch`][forebay.Pipeline.epoch], [`steps`][forebay.Pipeline.steps], [`Epochs`][forebay.Epochs], [`state_dict`][forebay.Pipeline.state_dict] | [Pipeline](pipeline.md#iterate-and-resume) |
| **Speed up** a pipeline | [`tune`][forebay.tune], [`Tuning`][forebay.Tuning], [`prime`][forebay.prime] | [Priming and tuning](priming.md) |
| **Find a problem** | [`check`][forebay.Pipeline.check], [`explain`][forebay.Pipeline.explain], [`trace`][forebay.trace], `forebay.errors` | [Diagnostics](diagnostics.md), [Logging](log.md) |
| **Index or write** a dataset | `forebay.index`, `forebay.ingest`, `forebay.writer`, `forebay.annotations` | [Data](data.md), [Command line](cli.md) |
| **Query** a dataset or a plan | `forebay.sql` | [SQL](sql.md) |
| **Extend** Forebay | [`Python`][forebay.Python], [`Pipeline.map`][forebay.Pipeline.map], [`forebay.kernel.Kernel`][forebay.kernel.Kernel] | [Kernels](kernels.md) |
| **Look up** an option or a type | `forebay.options`, `forebay.types` | [Options](options.md), [Native types](native.md) |

You can read the same text in Python, for example with `help(forebay.Image)`.
