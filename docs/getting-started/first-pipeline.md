# Your first pipeline

This page trains from a folder of JPEGs laid out like torchvision's `ImageFolder`
(`images/<class>/<file>.jpg`). If you want something to run right now, this makes a toy one:

```python
--8<-- "snippets/make_toy_images.py"
```

## Index, plan, pipeline

```python
--8<-- "snippets/first_pipeline.py"
```

```text
0 (64, 3, 224, 224) torch.float32 (64,) cuda:0
1 (64, 3, 224, 224) torch.float32 (64,) cuda:0
2 (64, 3, 224, 224) torch.float32 (64,) cuda:0
```

Three objects, each with one job:

**Dataset** is where the data is: here a manifest (`data/ds/_forebay/`) that points at the JPEGs in
place. Indexing reads no pixels and copies nothing; it records where each sample's bytes are, so
every later read is one ranged read. The same works on `s3://` URIs.

**Plan** decides what each step contains: which items, in what order. It does no IO and is a pure
function of its arguments, so the same plan built in a notebook gives the same steps as the training
job. `shuffle=` chooses how random the order is and what that costs in reads
([Shuffling and IO cost](../concepts/shuffle.md)).

**Pipeline** decides how each step is produced: `.image(size=224)` decodes and random-resized-crops
each image to 224×224 (the default `crop=fb.Crop.RANDOM_RESIZED`, as torchvision's
`RandomResizedCrop`), `.augment(...)` runs the augmentations as fused GPU kernels on the whole batch,
and `.to_torch("cuda:0")` hands each batch over as PyTorch tensors.

Iterating yields `(step, batch)`. `batch` is a dict: the lane's output (`image`) plus the dataset's
columns (`label`, here from the parent directory) and per-item metadata (`row`, the dataset row of
each item). The tensors are ready to use on your current CUDA stream: forebay makes that stream wait
on the batch's ready event, so the CPU never blocks.

## Resume

```python
torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, "ckpt.pt")
# later, on any number of GPUs:
pipe.load_state_dict(torch.load("ckpt.pt")["data"])
for step, batch in pipe:      # continues at the next step, same data
    ...
```

The state is two integers, the next step and the position in the item stream: the plan is a function, so
there is no shuffle buffer to save.

## Is the loader the bottleneck?

After (or during) a run, ask the pipeline what it spent its time on:

```python
report = pipe.explain()        # prints the report and returns it (forebay.explain.Report)
report.loader_bound            # True when the training loop waited on the loader
report.findings                # what to change, ordered by estimated gain
```

See [Explain and check](../concepts/explain.md), [Tuning](../concepts/tuning.md) and
[Baking](../concepts/bake.md) for what to do about it.
