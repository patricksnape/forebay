# Concepts

These pages explain how forebay works and the choices you make with it. Read [Design](design.md) first for
the why; the rest cover one topic each.

- [Design](design.md) explains why forebay plans every read before training, why that leads to priming, why
  it reads compressed data in byte ranges, and why it keeps a manifest beside the data. Object-store latency and request costs
  drive most of these choices.
- [Dataset, Plan, Pipeline](model.md) describes the three objects and what each one promises. The plan is
  a pure function of its arguments, which makes resume exact and keeps batches the same on any number of
  GPUs. The page also covers epochs, what a batch contains, what happens to samples that cannot be read,
  and how batches reach your CUDA stream.
- [The manifest](manifest.md) describes the small index forebay keeps beside your data: one row per sample
  saying where its bytes are. Indexing writes it and copies nothing.
- [Shuffling and IO cost](shuffle.md) shows how the randomness of the order decides how many reads it
  costs. It covers the shuffle modes and window plans, and how to compare them without reading anything.
- [Sampling and balance](sampling.md) covers which rows an epoch holds and how often (`where`, `Balance`,
  `Mixture`, `RepeatFactor`, `Weight`), what a batch may contain (`Distinct`, `Homogeneous`, `PerBatch`),
  and batches sized by a budget instead of a count.
- [Randomness](randomness.md) explains the draw key every random choice comes from, which uses of a row look
  the same, and how to draw your own random numbers, or seed another library, under the same rule.
- [Priming](priming.md) rewrites a dataset in the order and at the resolution a pipeline reads it.
- [Tuning](tuning.md) covers the runtime knobs that depend on the machine, and how to measure them.
- [Explain and check](explain.md) shows where the time went and what to change.
- [Choosing settings](performance.md) says what to set for RAM-resident data, NVMe, object stores, several
  GPUs, several experiments per GPU and CPU-only machines, and what each finding or symptom points to.
- [Memory and caching](memory.md) covers what a pipeline holds in host RAM, GPU memory and the page cache,
  the knobs that size it, and how to budget a container.
- [Reuse and caching](reuse.md) walks through the levels at which a repeated use of a row gets cheaper:
  oversampling in the plan, windows, decoded pools, the page cache and priming. It shows how to see each one before
  training.

If you are new to the library, start with [your first pipeline](../getting-started/first-pipeline.md). The
[guides](../guides/index.md) are organised by data type.
