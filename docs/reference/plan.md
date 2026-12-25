# Plan and sampling

A [`Plan`][forebay.Plan] decides what one sample is, which samples each step gets, and how
they are grouped into batches. Each of its arguments takes one of the types on this page.

| Question | Argument | Types |
|---|---|---|
| What is one sample? | `units=` | [Units](#forebay.units) |
| Which samples share a batch because of their shape or length? | `batching=` | [Batching](#batching) |
| In what order do they come? | `shuffle=` | [Order and shuffling](#order-and-shuffling) |
| Which rows come more often? | `weights=` | [Weights](#weights) |
| Which rows may share a batch? | `batching=` | [Batch rules](#batch-rules) |

[Shuffling and IO cost](../concepts/shuffle.md) and [Sampling and
balance](../concepts/sampling.md) explain the ideas.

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

::: forebay.RandomRows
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

::: forebay.Patches
    options:
      heading_level: 3

::: forebay.Anywhere
    options:
      heading_level: 3

::: forebay.Keyframe
    options:
      heading_level: 3

::: forebay.Even
    options:
      heading_level: 3

::: forebay.RowTime
    options:
      heading_level: 3

::: forebay.Point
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

Pass one of these as `Plan(batching=)` to group samples of similar shape or length into
batches.

::: forebay.Buckets
    options:
      heading_level: 3

::: forebay.BucketMetric
    options:
      heading_level: 3

::: forebay.Budget
    options:
      heading_level: 3

::: forebay.RandomSize
    options:
      heading_level: 3

## Order and shuffling

`Plan(shuffle=)` takes `Runs`, `Blocks`, `StorageWindow` or a member of
[`Shuffle`][forebay.options.Shuffle]. Use a `StorageWindow` when reads are slow or batches
must follow a rule. Use an `Order` to list the samples yourself.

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

Pass one of these as `Plan(weights=)` to draw some rows more often than others. To combine
several, multiply them.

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

Pass one of these as `Plan(batching=)` to control which rows may share a batch. Batches are composed from a pool of rows,
which `shuffle=forebay.StorageWindow(...)` sizes.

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

::: forebay.types.Rule
    options:
      heading_level: 3
      members: false
