# Priming and tuning

There are two ways to make a pipeline faster. *Priming* rewrites a dataset once, so that
training reads it faster. *Tuning* finds the fastest settings for a machine and never
changes the data.

Before you try either, check that training waits for data at all.
[`Pipeline.explain`][forebay.Pipeline.explain] tells you.

## Prime a dataset

Start with `prime_for`. It chooses the layout that suits a pipeline.
[Priming](../concepts/priming.md) explains what it changes.

::: forebay.priming.prime_for
    options:
      heading_level: 3

::: forebay.prime
    options:
      heading_level: 3

::: forebay.priming.ByColumn
    options:
      heading_level: 3

::: forebay.priming.plan_prime
    options:
      heading_level: 3

::: forebay.priming.PrimeReport
    options:
      heading_level: 3

::: forebay.priming.primed_pipeline
    options:
      heading_level: 3

::: forebay.gop.choose_gop
    options:
      heading_level: 3

## Prime on several machines

::: forebay.priming.shard
    options:
      heading_level: 3

::: forebay.priming.pending
    options:
      heading_level: 3

::: forebay.priming.run
    options:
      heading_level: 3

::: forebay.priming.commit
    options:
      heading_level: 3

::: forebay.priming.Shard
    options:
      heading_level: 3

## Resize while priming

`prime_for` sets these itself. If you call `forebay.prime` and want images stored at
exactly the size the pipeline needs, pass one of them as
`forebay.writer.Image(geometry=)`.

::: forebay.priming.Letterbox
    options:
      heading_level: 3

::: forebay.priming.ShortSide
    options:
      heading_level: 3

::: forebay.priming.Squash
    options:
      heading_level: 3

::: forebay.priming.Whole
    options:
      heading_level: 3

## Tune a pipeline

`forebay.tune` measures a pipeline on this machine and returns the settings to use. See
[Tuning](../concepts/tuning.md).

::: forebay.tune
    options:
      heading_level: 3

::: forebay.tuning.TuneReport
    options:
      heading_level: 3

::: forebay.Tuning
    options:
      heading_level: 3

## Settings

A `Tuning` is divided into these sections.

::: forebay.tuning.Loader
    options:
      heading_level: 3

::: forebay.tuning.IO
    options:
      heading_level: 3

::: forebay.tuning.Retry
    options:
      heading_level: 3

::: forebay.tuning.Image
    options:
      heading_level: 3

::: forebay.tuning.Video
    options:
      heading_level: 3

::: forebay.tuning.Tensor
    options:
      heading_level: 3

::: forebay.tuning.Pools
    options:
      heading_level: 3

::: forebay.tuning.Stages
    options:
      heading_level: 3

::: forebay.tuning.Python
    options:
      heading_level: 3

::: forebay.tuning.Text
    options:
      heading_level: 3
