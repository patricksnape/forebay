# Diagnostics

The methods that inspect a pipeline are on the [Pipeline](pipeline.md#inspect-a-run) page. This page describes what they
return, and the functions that are not tied to one pipeline. See [Explain and check](../concepts/explain.md).

## Before training

What `batch_schema`, `resources`, `token_budget` and `check` return.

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

What `Plan.quality`, `Plan.view`, `tradeoffs`, `diversity` and `ceiling` return.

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

What `explain` and `stats` return, and a timeline of a run.

::: forebay.explain.Report
    options:
      heading_level: 3

::: forebay.explain.Finding
    options:
      heading_level: 3

::: forebay.explain.HwJpeg
    options:
      heading_level: 3

::: forebay.PipelineStats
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

The exceptions to catch, all in `forebay.errors`. For those a pipeline raises about its data, see
[When samples fail](../concepts/model.md#find-out-what-failed).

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

What forebay can use on this machine.

::: forebay.capabilities.capabilities
    options:
      heading_level: 3

::: forebay.gpu_available
    options:
      heading_level: 3

::: forebay.Capabilities
    options:
      heading_level: 3

::: forebay.Gpu
    options:
      heading_level: 3

::: forebay.host
    options:
      heading_level: 3
      members: [limits, cores, available_ram_bytes, rss_bytes]
