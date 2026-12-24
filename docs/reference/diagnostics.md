# Diagnostics

To inspect a pipeline, call one of the methods on the
[Pipeline](pipeline.md#inspect-a-run) page. This page describes what those methods return.
It also has the functions that do not belong to one pipeline. [Explain and
check](../concepts/explain.md) shows how to use them.

## Before training

These are the results of `batch_schema`, `resources`, `token_budget` and `check`.

::: forebay.schema.BatchSchema
    options:
      heading_level: 3

::: forebay.schema.BatchField
    options:
      heading_level: 3

::: forebay.resources.Resources
    options:
      heading_level: 3

::: forebay.resources.Use
    options:
      heading_level: 3

::: forebay.resources.Place
    options:
      heading_level: 3

::: forebay.resources.CacheModel
    options:
      heading_level: 3

::: forebay.token_budget.TokenBudget
    options:
      heading_level: 3

::: forebay.token_budget.SourceBudget
    options:
      heading_level: 3

::: forebay.check.CheckReport
    options:
      heading_level: 3

::: forebay.check.Issue
    options:
      heading_level: 3

## The plan

These are the results of `Plan.quality`, `Plan.view`, `tradeoffs`, `diversity` and
`ceiling`.

::: forebay.quality.PlanQuality
    options:
      heading_level: 3

::: forebay.quality.Measure
    options:
      heading_level: 3

::: forebay.plan_view.PlanView
    options:
      heading_level: 3

::: forebay.plan_view.Estimate
    options:
      heading_level: 3

::: forebay.plan_view.Ceiling
    options:
      heading_level: 3

::: forebay.tradeoffs.Tradeoffs
    options:
      heading_level: 3

::: forebay.quality.Across
    options:
      heading_level: 3

::: forebay.quality.Window
    options:
      heading_level: 3

::: forebay.quality.compare
    options:
      heading_level: 3

::: forebay.quality.StorageModel
    options:
      heading_level: 3

## During and after training

These are the results of `explain` and `stats`, and the functions that record a timeline
of a run.

::: forebay.explain.Report
    options:
      heading_level: 3

::: forebay.explain.Finding
    options:
      heading_level: 3

::: forebay.explain.HwJpeg
    options:
      heading_level: 3

::: forebay.types.PipelineStats
    options:
      heading_level: 3

::: forebay.trace
    options:
      heading_level: 3

::: forebay.add_to_torch_trace
    options:
      heading_level: 3

::: forebay.debug
    options:
      heading_level: 3

## Errors

These are the exceptions to catch, all in `forebay.errors`. [When samples
fail](../concepts/model.md#find-out-what-failed) describes the ones a pipeline raises
about its data.

::: forebay.errors.StepFailed
    options:
      heading_level: 3

::: forebay.errors.TooManyFailures
    options:
      heading_level: 3

::: forebay.errors.ReadFailed
    options:
      heading_level: 3

::: forebay.errors.DataError
    options:
      heading_level: 3

::: forebay.errors.CheckFailed
    options:
      heading_level: 3

::: forebay.errors.VerifyFailed
    options:
      heading_level: 3

::: forebay.errors.OverBudget
    options:
      heading_level: 3

::: forebay.errors.KernelNotCached
    options:
      heading_level: 3

::: forebay.errors.FailedSample
    options:
      heading_level: 3

::: forebay.errors.Stage
    options:
      heading_level: 3

## The machine

These functions tell you what Forebay can use on this machine.

::: forebay.capabilities.capabilities
    options:
      heading_level: 3

::: forebay.gpu_available
    options:
      heading_level: 3

::: forebay.types.Capabilities
    options:
      heading_level: 3

::: forebay.types.Gpu
    options:
      heading_level: 3

::: forebay.host
    options:
      heading_level: 3
      members: [limits, cores, available_ram_bytes, rss_bytes]
