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

First the data is indexed, then three objects each do one job.

**Indexing** ([`forebay.index.files`][forebay.index.files]) writes a *manifest*, a directory
(`data/ds/_forebay/`) of Feather v2 files with one row per sample saying where its bytes are, plus its labels (`label="parent"`: the
parent directory). Nothing is copied, and every later read of a sample is one ranged read.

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

What is in it, how to read it yourself, and the other layouts: [The manifest](../concepts/manifest.md).

**Dataset** opens the manifest: `forebay.Dataset("data/ds")` is the dataset's rows, their columns and where
their bytes are.

**Plan** decides what each step contains: which items, in what order. It does no IO and is a pure
function of its arguments, so the same plan built in a notebook gives the same steps as the training
job. `shuffle=` chooses how random the order is and what that costs in reads
([Shuffling and IO cost](../concepts/shuffle.md)).

**Pipeline** decides how each step is produced: `.image(size=224)` decodes and random-resized-crops
each image to 224×224, `.augment(...)` runs the augmentations as fused GPU kernels on the whole batch,
and `.to_torch("cuda:0")` hands each batch over as PyTorch tensors.

Iterating yields `(step, batch)`. `batch` is a dict: the lane's output (`image`) plus the dataset's
columns (`label`, here from the parent directory) and per-item metadata (`row`, the dataset row of
each item). The tensors are ready to use on your current CUDA stream: forebay makes that stream wait
on the batch's ready event, so the CPU never blocks.

## Epochs

Iterating `pipe` is a continuous stream of steps: it does not stop at the end of an epoch, so a training loop
ends it (`break`, or a step count).

- **A new order each epoch.** The default shuffle draws a fresh permutation of the rows per epoch, from the
  seed. Block shuffles (`forebay.Runs`, `forebay.Blocks`) keep the same groups of storage-adjacent rows, so
  reads stay large, and reshuffle which groups share a batch and in what order. `forebay.Shuffle.NONE` is
  storage order every epoch ([Shuffling and IO cost](../concepts/shuffle.md)).
- **New augmentations each epoch.** Every random draw (a crop, a flip, a jitter) is a function of the seed
  and the sample's position in the stream, which keeps increasing, so an image is cropped differently each
  time it comes round. The same seed gives the same epochs on any machine, and a resumed run continues
  with exactly the draws it would have had.

- **The last step of an epoch.** When the epoch's length is not a multiple of the batch, the default,
  `forebay.Last.WRAP`, fills the last step with the first items of the next epoch, so every batch is full
  and no item is skipped. `Plan(last=forebay.Last.DROP)` skips the short step instead, and
  `forebay.Last.PARTIAL` delivers it as a smaller batch: every item exactly once, for evaluation.
- **Which epoch a batch is from.** `batch["epoch"]` holds each item's epoch (a wrapped step holds two).
- **One epoch at a time.** `pipe.epoch(e)` iterates exactly the steps of epoch `e`, then stops;
  `len(pipe)` is the steps in an epoch, and `pipe.epoch_bounds(e)` its `[first, end)` steps.

```python
for epoch in range(10):
    for step, batch in pipe.epoch(epoch):
        ...
```

Details and an example: [Epochs](../concepts/model.md#epochs).

## Resume

```python
torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, "ckpt.pt")
# later, on any number of GPUs:
pipe.load_state_dict(torch.load("ckpt.pt")["data"])
for step, batch in pipe:      # continues at the next step, same data
    ...
```

The plan is a function, so there is no shuffle buffer to save: the state is the next step, the position in
the item stream, and a fingerprint of the plan (its settings and the dataset's rows). Loading checks the
fingerprint, so a checkpoint cannot silently resume on a different plan (another batch size, seed or shuffle, or a
re-indexed dataset); a dataset moved elsewhere still resumes. It is a plain dict
([`forebay.ResumeState`][forebay.ResumeState]), so `torch.load` reads it with `weights_only=True`, and frameworks
that checkpoint data loaders (Lightning, Accelerate, torchdata's `StatefulDataLoader`) save it for you.

A `Plan` itself pickles (`pickle.dumps(plan)`), so a checkpoint can also carry the plan it was trained with,
unless its `Order` is a Python function: forebay does not serialize functions, and pickling one raises.

## Is the loader the bottleneck?

After (or during) a run, ask the pipeline what it spent its time on:

```python
report = pipe.explain()        # prints the report below and returns it
```

```text
--8<-- "snippets/output/explain_report.txt:3:15"
```

The verdict says whether the training loop waited for the loader; each numbered finding is what to change,
most valuable first. The same report as data:

```python
report.loader_bound            # True: the loop waited for batches
f = report.findings[0]         # a forebay.explain.Finding
f.title                        # "Measure this machine's IO knobs (forebay.tune)"
f.why                          # the measurement behind it
f.do                           # the code that applies it: "rep = forebay.tune(pipe); ..."
f.gain, f.kind                 # its estimated speedup (orders the findings), and SPEED / COST / QUALITY
```

When the loop did not wait (`loader_bound` is `False`), the report says there is nothing to change. See
[Choosing settings](../concepts/performance.md#find-the-bottleneck-then-remove-it) for the loop of explain,
tune and bake, and [Explain and check](../concepts/explain.md) for every finding.
