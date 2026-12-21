# Priming and tuning

Priming rewrites a dataset once, so that training reads it faster. Tuning finds the fastest settings for a machine, and
never changes the data. Before either, let [`Pipeline.explain`][forebay.Pipeline.explain] tell you whether training waits
for data at all.

## Prime a dataset

Start with `prime_for`, which chooses the layout for a pipeline. See [Priming](../concepts/priming.md).

::: forebay.priming.prime_for
    options:
      heading_level: 3

::: forebay.prime
    options:
      heading_level: 3

::: forebay.priming.plan_prime
    options:
      heading_level: 3

::: forebay.priming.PrimeReport
    options:
      heading_level: 3

::: forebay.priming.VerifyFailed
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

`prime_for` sets these itself. Use them as `forebay.writer.Image(geometry=)` when you call `forebay.prime` and want the
images stored at exactly the size that the pipeline needs.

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

See [Tuning](../concepts/tuning.md).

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
