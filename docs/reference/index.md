# API reference

Everything public is under `import forebay`. The pages group the API by job.

| page | contents |
|---|---|
| [Pipeline](pipeline.md) | `forebay.Pipeline`, its lanes (`.image`, `.video`, `.audio`, `.patches`, `.tensor`), stages and outputs |
| [Data](data.md) | datasets, packs, unit tables, blobs, kinds, annotations, indexing tools |
| [Plan and sampling](plan.md) | `forebay.Plan`, shuffle modes, balance, mixtures, rules |
| [Transforms](augment.md) | sizing transforms, geometric and photometric ops, RandAugment, Mixup, Mosaic, heatmaps, clips |
| [Text](text.md) | tokenizer and caption ops |
| [Prime and tuning](priming.md) | `forebay.prime`, `forebay.priming.prime_for`, `forebay.Tuning`, `forebay.tune` |
| [Lance datasets](lance.md) | `forebay.lance`: indexing a Lance dataset in place (pylance) |
| [SQL](sql.md) | query dataset labels and inspect planned samples and steps |
| [Diagnostics](diagnostics.md) | `explain()`, `check()`, `tradeoffs()`, the plan view |
| [Options](options.md) | every option enum |
| [Kernels](kernels.md) | custom Triton kernels as stages |
| [Native types](native.md) | `GpuTensor`, `DeviceView` |
