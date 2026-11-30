# Your first pipeline

This page trains from a folder of JPEGs laid out like torchvision's `ImageFolder`, as
`images/<class>/<file>.jpg`. To have something to run right away, this script makes a toy one.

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

First the data is indexed, then three objects each do one job.

**Indexing** with [`forebay.index.files`][forebay.index.files] writes a *manifest*. The manifest is a
directory, here `data/ds/_forebay/`, of Feather v2 files. It has one row per sample that says where the
sample's bytes are, plus its labels, which in this example come from the parent directory. Nothing is
copied, and every later read of a sample is one ranged read.

<div class="fb-sheet" markdown="0">
<table>
<caption>data/ds/_forebay/rows.arrow (256 rows; the first 3)</caption>
<thead><tr><th class="fb-rownum">row</th><th class="fb-loc">image.object</th><th class="fb-loc">image.offset</th><th class="fb-loc">image.len</th><th>label</th><th>class</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>0 <small>(images/cat/000.jpg)</small></td><td>0</td><td>7473</td><td>0</td><td>cat</td></tr>
<tr><td class="fb-rownum">1</td><td>1 <small>(images/cat/001.jpg)</small></td><td>0</td><td>4766</td><td>0</td><td>cat</td></tr>
<tr><td class="fb-rownum">2</td><td>2 <small>(images/cat/002.jpg)</small></td><td>0</td><td>3661</td><td>0</td><td>cat</td></tr>
</tbody>
</table>
</div>

[The manifest](../concepts/manifest.md) describes what is in it, how to read it yourself, and the other
layouts.

**Dataset** opens the manifest. A `forebay.Dataset` holds the dataset's rows, their columns and where
their bytes are.

**Plan** decides what each step contains: which items, and in what order. It does no IO and is a pure
function of its arguments, so the same plan built in a notebook gives the same steps as the training job.
The shuffle setting chooses how random the order is and what that costs in reads
([Shuffling and IO cost](../concepts/shuffle.md)).

**Pipeline** decides how each step is produced. The image lane decodes each image and takes a random
resized crop of 224×224. The augment stage runs the augmentations as fused GPU kernels on the whole batch.
The output hands each batch over as PyTorch tensors on `cuda:0`.

Iterating yields `(step, batch)` pairs. `batch` is a dict. It holds the lane's output, `image`, plus the
dataset's columns, such as `label`, and per-item metadata such as `row`, the dataset row of each item. The
tensors are ready to use on your current CUDA stream. forebay makes that stream wait on the batch's ready
event, so the CPU never blocks.

## Epochs

Iterating `pipe` gives a continuous stream of steps. It does not stop at the end of an epoch, so the
training loop ends it, with a `break` or a step count.

- **A new order each epoch.** The default shuffle draws a fresh permutation of the rows for each epoch,
  from the seed. The block shuffles, `forebay.Runs` and `forebay.Blocks`, keep the same groups of
  storage-adjacent rows so that reads stay large. They reshuffle which groups share a batch, and in what
  order. `forebay.Shuffle.NONE` reads in storage order every epoch
  ([Shuffling and IO cost](../concepts/shuffle.md)).
- **New augmentations each epoch.** Every random draw, such as a crop, a flip or a jitter, is a function of
  the seed and the sample's position in the stream. That position keeps increasing, so an image is cropped
  differently each time it comes round. The same seed gives the same epochs on any machine, and a resumed
  run continues with exactly the draws it would have had.
- **The last step of an epoch.** The epoch's length may not be a multiple of the batch. The default,
  `forebay.Last.WRAP`, then fills the last step with the first items of the next epoch, so every batch is
  full and no item is skipped. `forebay.Last.DROP` skips the short step instead. `forebay.Last.PARTIAL`
  delivers it as a smaller batch, so every item appears exactly once, which suits evaluation.
- **Which epoch a batch is from.** `batch["epoch"]` holds each item's epoch. A wrapped step holds two.
- **One epoch at a time.** `pipe.epoch(e)` iterates exactly the steps of epoch `e`, then stops.
  `len(pipe)` is the number of steps in an epoch, and `pipe.epoch_bounds(e)` gives the `[first, end)` steps
  of epoch `e`.

```python
for epoch in range(10):
    for step, batch in pipe.epoch(epoch):
        ...
```

[Epochs](../concepts/model.md#epochs) has the details and an example.

## Resume

```python
torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, "ckpt.pt")
# later, on any number of GPUs:
pipe.load_state_dict(torch.load("ckpt.pt")["data"])
for step, batch in pipe:      # continues at the next step, same data
    ...
```

The plan is a function, so there is no shuffle buffer to save. The state is the next step, the position
in the item stream, and a fingerprint of the plan made from its settings and the dataset's rows. Loading
checks the fingerprint, so a checkpoint cannot silently resume on a different plan, such as one with
another batch size, seed or shuffle, or a re-indexed dataset. A dataset moved elsewhere still resumes.

The state is a plain dict, a [`forebay.ResumeState`][forebay.ResumeState], so `torch.load` reads it with
`weights_only=True`. Frameworks that checkpoint data loaders, such as Lightning, Accelerate and torchdata's
`StatefulDataLoader`, save it for you.

A `Plan` can be pickled, so a checkpoint can also carry the plan it was trained with. The exception is a
plan whose `Order` is a Python function: forebay does not serialize functions, and pickling one raises an
error.

## Is the loader the bottleneck?

During or after a run, ask the pipeline what it spent its time on.

```python
report = pipe.explain()        # prints the report below and returns it
```

```text
--8<-- "snippets/output/explain_report.txt:3:15"
```

The verdict says whether the training loop waited for the loader. Each numbered finding is a change to
make, with the most valuable first. The report is also available as data.

```python
report.loader_bound            # True: the loop waited for batches
f = report.findings[0]         # a forebay.explain.Finding
f.title                        # "Measure this machine's IO knobs (forebay.tune)"
f.why                          # the measurement behind it
f.do                           # the code that applies it: "rep = forebay.tune(pipe); ..."
f.gain, f.kind                 # its estimated speedup (orders the findings), and SPEED / COST / QUALITY
```

When the loop did not wait, `loader_bound` is `False` and the report says there is nothing to change.
[Choosing settings](../concepts/performance.md#find-the-bottleneck-then-remove-it) describes the loop of
explain, tune and prime, and [Explain and check](../concepts/explain.md) lists every finding.
