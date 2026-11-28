# Concepts

How forebay is put together, and the choices you make with it.

- [Design](design.md): why forebay plans every read before training, why that leads to baking, why it
  reads compressed data in byte ranges (object-store latency and request costs), and why Lance.

- [Dataset, Plan, Pipeline](model.md): the three objects and what each one promises. The plan is a pure
  function of its arguments, which is what makes resume exact and batches independent of the number of
  GPUs. Also: epochs, what a batch contains, what happens to samples that cannot be read, and how batches
  reach your CUDA stream.
- [Shuffling and IO cost](shuffle.md): how random the order is decides how many reads it costs. The
  shuffle modes, window plans, and how to compare them without reading anything.
- [Sampling and balance](sampling.md): which rows an epoch holds and how often (`where`, `Balance`,
  `Mixture`, `RepeatFactor`, `Weight`), what a batch may contain (`Distinct`, `Homogeneous`,
  `PerBatch`), and batches sized by a budget instead of a count.
- [Baking](bake.md): rewriting a dataset in the order and resolution a pipeline reads it.
- [Tuning](tuning.md): the runtime knobs that depend on the machine, and how to measure them.
- [Explain and check](explain.md): where the time went, and what to change.
- [Choosing settings](performance.md): what to set for RAM-resident data, NVMe, object stores, several GPUs, several experiments per GPU and CPU-only machines, and what each finding or symptom points to.
- [Memory and caching](memory.md): what a pipeline holds in host RAM, GPU memory and the page cache, the knobs
  that size it, and how to budget a container.

New to the library? Start with [your first pipeline](../getting-started/first-pipeline.md); the
[guides](../guides/index.md) are organised by data type.
