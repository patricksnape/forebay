# API reference

Everything public is importable as `import forebay as fb` (Lance datasets: `import forebay.lance as fl`); the
pages group it by job.

| page | contents |
|---|---|
| [Pipeline](pipeline.md) | `fb.Pipeline`, its lanes (`.image`, `.video`, `.audio`, `.patches`, `.tensor`), stages and outputs |
| [Data](data.md) | datasets, packs, unit tables, blobs, kinds, annotations, indexing tools |
| [Plan and sampling](plan.md) | `fb.Plan`, shuffle modes, balance, mixtures, rules |
| [Augmentation](augment.md) | geometric and photometric ops, RandAugment, Mixup, Mosaic, heatmaps, clips |
| [Text](text.md) | tokenizer and caption ops |
| [Bake and tuning](bake.md) | `fb.bake`, `fb.bake_for`, `fb.Tuning`, `fb.tune` |
| [Lance datasets](lance.md) | `forebay.lance`: writing and reading Lance datasets, building their manifests |
| [Diagnostics](diagnostics.md) | `explain()`, `check()`, `tradeoffs()`, the plan view |
| [Options](options.md) | every enum |
| [Kernels](kernels.md) | custom Triton kernels as stages |
| [Native types](native.md) | `GpuTensor`, `DeviceView` |
