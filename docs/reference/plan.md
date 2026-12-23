# Plan and sampling

A [`Plan`][forebay.Plan] decides what one sample is, which samples each step gets, and how they are grouped into
batches. Its arguments take the types on this page. The concepts are explained in [Shuffling and IO cost](../concepts/shuffle.md) and
[Sampling and balance](../concepts/sampling.md).

## The plan

::: forebay.Plan
    options:
      heading_level: 3

## Units { #forebay.units }

Pass one of these as `Plan(units=)` to say what one sample is.

::: forebay.units
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: forebay.Rows
    options:
      heading_level: 3

::: forebay.Clips
    options:
      heading_level: 3

::: forebay.Tile
    options:
      heading_level: 3

::: forebay.ThreeViews
    options:
      heading_level: 3

::: forebay.CenterView
    options:
      heading_level: 3

::: forebay.Spans
    options:
      heading_level: 3

::: forebay.Boxes
    options:
      heading_level: 3

::: forebay.Anywhere
    options:
      heading_level: 3

::: forebay.Foreground
    options:
      heading_level: 3

::: forebay.ByClass
    options:
      heading_level: 3

::: forebay.Grid
    options:
      heading_level: 3

::: forebay.TokenWindows
    options:
      heading_level: 3

::: forebay.DocumentPacking
    options:
      heading_level: 3

::: forebay.DocumentOrder
    options:
      heading_level: 3

## Batching

Pass one of these as `Plan(batching=)` to group samples of similar shape or length into batches.

::: forebay.Buckets
    options:
      heading_level: 3

::: forebay.BucketMetric
    options:
      heading_level: 3

::: forebay.Budget
    options:
      heading_level: 3

## Order and shuffling

Pass `Runs` or `Blocks` as `Plan(shuffle=)`, next to the members of [`Shuffle`][forebay.options.Shuffle]. Use a
`StorageWindow` when reads are slow or batches must follow a rule, and an `Order` to list the samples yourself.

::: forebay.Runs
    options:
      heading_level: 3
      members: false

::: forebay.Blocks
    options:
      heading_level: 3
      members: false

::: forebay.StorageWindow
    options:
      heading_level: 3

::: forebay.Order
    options:
      heading_level: 3

## Weights

Pass one of these as `Plan(weights=)` to draw some rows more often than others. Multiply them to combine their
effects.

::: forebay.Balance
    options:
      heading_level: 3
      members: false

::: forebay.Mixture
    options:
      heading_level: 3
      members: false

::: forebay.Spread
    options:
      heading_level: 3

::: forebay.Schedule
    options:
      heading_level: 3
      members: false

::: forebay.RepeatFactor
    options:
      heading_level: 3
      members: false

::: forebay.Weight
    options:
      heading_level: 3
      members: false

## Batch rules

Pass one of these as `Plan(rule=)` to control which rows may share a batch. Rules need a `Plan(window=)`.

::: forebay.Distinct
    options:
      heading_level: 3
      members: false

::: forebay.Homogeneous
    options:
      heading_level: 3
      members: false

::: forebay.PerBatch
    options:
      heading_level: 3
      members: false

::: forebay.Rule
    options:
      heading_level: 3
      members: false
