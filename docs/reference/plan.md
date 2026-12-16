# Plan and sampling

A [`Plan`][forebay.Plan] decides which samples each step gets. Its arguments take the types on this page. The concepts
are explained in [Shuffling and IO cost](../concepts/shuffle.md) and
[Sampling and balance](../concepts/sampling.md).

## The plan

::: forebay.Plan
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
