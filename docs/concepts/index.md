# Concepts

How can you see the batch at step 1000 before you’ve run step 0?
Start with [Why Forebay plans ahead](design.md) to see how this works and
what it means for the way Forebay reads and stores data.

[Dataset, Plan, Pipeline](model.md) follows the same batch in Python.
You can run the example with the [images from Getting started](../getting-started/first-pipeline.md).

## How does Forebay choose samples?

- [The manifest](manifest.md) describes the index that tells Forebay where to find each row.
- [Sampling and balance](sampling.md) explains how to select rows, mix datasets and set rules for each batch.
- [Shuffling and IO cost](shuffle.md) compares sample orders by the number of reads they require.
- [Randomness](randomness.md) explains when repeated samples get the same augmentation and how to reproduce random choices in your own code.

## What affects loading speed?

- [Explain and check](explain.md) shows how to check a plan and find out where a pipeline spends its time.
- [Choosing settings](performance.md) helps you interpret those results for your hardware and storage.
- [Tuning](tuning.md) shows how to measure the effect of different settings on your machine.
- [Priming](priming.md) explains when it’s worth writing a copy of your data in the order your pipeline reads it.
- [Memory and caching](memory.md) covers host memory, GPU memory and the page cache.
- [Reuse and caching](reuse.md) explains when Forebay can avoid reading or decoding the same sample twice.
