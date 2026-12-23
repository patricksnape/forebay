# Sampling and balance

Suppose your dataset contains 240 images labelled `cat` and only 10 labelled
`owl`. Shuffling changes their order, but you’ll still see 24 cats for every
owl over a full pass. How do you give the two classes equal weight? And does
balancing the epoch guarantee that every batch contains an owl?

[`forebay.Plan`][forebay.Plan] lets you control these choices separately.

| Question | Argument | Example |
|---|---|---|
| Which rows are eligible? | `where=` | `"split == 'train' and quality > 0.3"` |
| How often should each row appear? | `weights=`, `epoch_size=` | `forebay.Balance("label")` |
| What must each batch contain? | `rule=` | `forebay.PerBatch("label", k=4)` |
| What if I already know the order? | `order=` | [`forebay.Order(curriculum)`](#an-explicit-order-order) |

Balancing the epoch changes how often each class appears overall. To control
the mix within each batch, use a [batch rule](#what-a-batch-may-hold-rules).
You can check either choice with [`plan.view()`][forebay.Plan.view] before
you build a pipeline or decode any images.

The examples use a dataset of 400 images. Run this script to create it.
The `kind` column contains four classes (240 cats, 100 dogs, 50 foxes and
10 owls). Each image also has an `origin`, a `group`, a `quality` score
and a set of `objects` tags.

```python
--8<-- "snippets/make_toy_imbalanced.py"
```

## What is an item

By default an item is a row of the dataset: an image, an audio clip or one record. For video, one row is
one video, so which *clips* are drawn is a second question. The plan's `units` argument answers it, with
[`forebay.Clips`][forebay.Clips]:

| `units=` | an item is | use |
|---|---|---|
| `forebay.Clips(frames)` | a whole video (a random clip inside it) | one clip per video per epoch |
| `forebay.Clips(frames, tile=forebay.Tile(len, stride=stride))` | a `len`-second span every `stride` seconds of every video | long videos weigh more |
| `forebay.Clips(frames, within=set)` | a span of an annotation set (`start`, `end`, and its columns) | scenes, events, captions, actions, tracks |
| `forebay.Clips(frames, within=set, tile=forebay.Tile(seconds, stride=stride))` | fixed windows over each span of a set | windows of annotated actions |
| `forebay.Clips(frames, group=col, tile=forebay.Tile(frames=n, stride=k))` | a window of `n` frame rows every `k` rows of each run of `col` ([frames stored as rows](../guides/clips.md)) | every pair of consecutive frames (optical flow) |
| `forebay.Clips(frames, per_row=k, align=forebay.Align.EVEN, views=forebay.ThreeViews(short))` | `k` evenly placed clips per video, times three spatial views | test-time multi-view |

Audio windows ([`forebay.Spans`][forebay.Spans]), boxes of volumes ([`forebay.Boxes`][forebay.Boxes]) and
token windows ([`forebay.TokenWindows`][forebay.TokenWindows]) are units in the same way.

With units, `where`, `weights` and `rule` apply to *units*. A unit has its video's attributes, its
span's columns, `seconds` (its length) and `row` (its video, as a category). For example,
`Distinct("row")` puts at most one unit of a video in a batch. The [video guide](../guides/video.md)
covers the video side. Everything below applies to images, audio and units alike, and "row" means "item".

## Attributes

`where`, weight terms and rules refer to **attributes**. These are per-item values that come from the
dataset's own columns and from [annotations](../guides/annotations.md). Each attribute has a kind:

| kind | holds | groups by |
|---|---|---|
| category | strings or ints, stored as codes with their names (a missing value is code -1; `where="label != None"` leaves it out) | value |
| numeric | numbers, as float64 (a missing value, NaN or a null in an integer column, is NaN) | integer-valued numerics group by value; others can only be used by `Weight` and `where` |
| tags | several categories per item (a list, or a separated string) | each tag |

`forebay.attributes(dataset)` lists them. A [`forebay.Fields`][forebay.Fields] source adds them to each batch,
and the plan view can join them to the plan.

## Which rows: `where`

`where` is a string expression over attributes. It is parsed, not evaluated. Only comparisons, `and`,
`or`, `not`, `in`, `not in`, arithmetic and the functions `abs()` and `isnan()` are allowed, and anything
else raises `ValueError`. Categories compare by name (`kind == 'cat'`) or by code. Tags compare by
membership (`'ball' in objects`, or `objects == 'ball'`). Rows that fail the expression have zero uses,
and if no row passes, building the plan raises.

```python
forebay.Plan(ds, where="split == 'train' and quality > 0.3")
forebay.Plan(ds, where="kind in ['dog', 'fox'] or 'ball' in objects")
```

The expression is compiled to SQL and run by DataFusion, forebay's SQL engine, with NumPy's semantics: a
missing number (NaN) fails every comparison but `!=`.

### Rows selected elsewhere: `rows`

When the selection is a query over more labels than fit in one process, run it where the labels are, in
Trino, Spark or DuckDB over a primed dataset's Parquet label table, and pass the result. `rows` takes row
numbers, or a table with a `_row` column, and narrows the plan as `where` does; the two combine.

```python
selected = trino.query(
    "SELECT _row FROM lake.labels WHERE quality > 0.8 AND camera IN ('a', 'b')"
)
forebay.Plan(ds, rows=selected, weights=forebay.Balance("species"))
# the same, in process
forebay.Plan(ds, rows=ds.sql("SELECT _row FROM labels WHERE label < 500"))
```

### The working set

A rerun of the same plan starts without loading every attribute. Compiling `where`, `rows` and the
weight terms gives every row its expected uses per epoch, one float64 per row. This is the plan's working
set, and forebay caches it in `~/.cache/forebay/working`. A later run of the same plan maps the cached
table instead.

The cache key is those plan fields plus the dataset's identity: the sizes and times of its manifest files,
and the versions of its annotation sets. Any change to the dataset or its annotations compiles a new
working set. Plans whose rule groups by an attribute, and plans over units, compile every time.

## How often: weights and the epoch

Every row has an *expected number of uses per epoch*. Without weights, that is 1 for rows that pass
`where` and 0 for the rest. Weights change it, and the **epoch size**, the sum of the uses, is then the
first of these that applies:

1. `epoch_size`, if you give it. The weights then only say how to split that many uses.
2. If a term fixes absolute uses (`RepeatFactor`, or `Mixture` with `repeat` or `count`), the sum of
   those uses.
3. Otherwise, the number of rows that pass `where`. Relative terms redistribute uses; they do not add any.

A plain `Sequence[float]` of weights is the same thing written out: the expected uses of each item (for
video, each video). A weight of 0.5 means every other epoch on average, and 3 means three uses per epoch.

The number of steps follows from the epoch size: `epoch_size / batch`, rounded up. The last step of an
epoch holds the first items of the next ([Epochs](model.md#epochs)). The tables below count each epoch's
own uses.

## Weight terms

| term | weight of a row | what it is for |
|---|---|---|
| [`forebay.Balance(attr, alpha=0)`][forebay.Balance] | `n_g ** (alpha - 1)` for its group of size `n_g`, so group `g`'s share of uses is `~ n_g ** alpha` | alpha 0: every group equally often; 1: as stored; 0.5: temperature sampling |
| [`forebay.Mixture(attr, proportion= / repeat= / count=)`][forebay.Mixture] | exactly one of: shares of the epoch per group, expected uses of each row of a group, uses of the whole group | name the groups you care about, leave the rest |
| [`forebay.RepeatFactor(attr, thresh)`][forebay.RepeatFactor] | `max(1, sqrt(thresh / f))`, `f` the share of rows with the value | LVIS repeat-factor sampling: rare classes repeated, nothing dropped |
| [`forebay.Weight(attr)`][forebay.Weight] | the numeric attribute (NaN counts as 0) | quality scores, importance weights |

`Balance` and `Mixture` with `proportion` are *relative*: they redistribute a fixed number of uses.
`RepeatFactor` and `Mixture` with `repeat` or `count` are *absolute*: they add uses. A rare row that is
repeated gets an extra use, not a use taken from another row.

Here is what each term does to the class distribution, planned and counted without reading an image:

```python
--8<-- "snippets/sampling_terms.py"
```

```text
as stored
400 uses, 10 steps  cat 240  dog 100  fox  50  owl  10
Balance('kind')                   every class equally often
400 uses, 10 steps  cat 100  dog 100  fox 100  owl 100
Balance('kind', alpha=0.5)        halfway between equal and as stored
400 uses, 10 steps  cat 174  dog 112  fox  79  owl  35
RepeatFactor('kind', 0.2)         rare classes repeated, nothing dropped
432 uses, 11 steps  cat 240  dog 100  fox  64  owl  28
Mixture(proportion={'owl': 0.25}) owl is a quarter of the epoch
400 uses, 10 steps  cat 185  dog  77  fox  38  owl 100
Mixture(repeat={'owl': 5})        each owl five times
440 uses, 11 steps  cat 240  dog 100  fox  50  owl  50
where="kind != 'cat'"             cats removed
160 uses,  4 steps  cat   0  dog 100  fox  50  owl  10
Balance, epoch_size=800
800 uses, 20 steps  cat 200  dog 200  fox 200  owl 200
```

`Balance` keeps the epoch at 400 uses and moves them toward the rare classes. Each of the 10 owls is
drawn ten times, 10 times as often as stored. `RepeatFactor` keeps every cat and adds uses of the rare
classes, so the epoch grows to 432 uses in 11 steps, and 8 of the last step's 40 slots belong to the next
epoch. `Mixture` with `repeat` does the same with a factor you choose. With an epoch size of 800, the same
`Balance` weights are spread over twice as many uses.

A numeric weight does the same for a continuous attribute. Rows of weight 0 are excluded, and a heavily
weighted row is used more than once, so fewer different rows are seen:

```python
--8<-- "snippets/sampling_weight.py"
```

```text
as stored                    400 uses, 400 different rows, mean quality 0.50
Weight('quality')            400 uses, 304 different rows, mean quality 0.66
where='quality > 0.5'        207 uses, 207 different rows, mean quality 0.75
```

### Tags

An item with several tags belongs to several groups, and each term resolves that in its own way.

- `Balance` with `forebay.Multi.RAREST` (the default) weights an item by its rarest tag.
- `Balance` with `forebay.Multi.SUM` sums over an item's tags, so every tag gets an equal share of draws,
  spread over the items that contain it. This is mmdet3d's CBGS ([av2_cbgs](../examples/av2_cbgs.md)).
  Items without tags get weight 0 under `SUM`.
- `RepeatFactor` takes the largest factor over an item's tags, as detectron2 does
  ([detection_lvis](../examples/detection_lvis.md)).
- `Mixture` works over categories only. Tags are ambiguous for it, so it raises.

```python
--8<-- "snippets/sampling_tags.py"
```

```text
as stored                             400 uses  cat 240  dog 100  fox  50  owl  10  ball 117  bone  50
Balance('objects')                    400 uses  cat 107  dog 126  fox  84  owl  83  ball 160  bone  85
Balance('objects', multi=Multi.SUM)   400 uses  cat 103  dog 152  fox  76  owl  69  ball 185  bone 111
RepeatFactor('objects', 0.2)          445 uses  cat 240  dog 114  fox  63  owl  28  ball 135  bone  64
where="'ball' in objects"             117 uses  cat  64  dog  32  fox  16  owl   5  ball 117  bone  15
```

Each count is of uses of images that *contain* the tag, so an image is counted under every tag it has.
Because `RAREST` weights each image by its rarest tag, the common tags that ride along rise too: `ball`
goes from 117 to 160 uses. The classes end up near equal shares, not at them.

### Multiplying terms

Terms multiply per row, and the product is then scaled to the epoch size:

```python
forebay.Plan(
    ds,
    weights=forebay.Balance("kind")
    * forebay.Mixture("origin", proportion={"internal": 0.5}),
)
```

This is a product of two per-row weights, not a joint constraint. The result balances both attributes
only as far as the data allows:

```python
--8<-- "snippets/sampling_product.py"
```

```text
as stored
400 uses in the epoch
  internal cat  60  dog  22  fox  11  owl   2
  web      cat 180  dog  78  fox  39  owl   8
Balance('kind') * Mixture('origin', proportion={'internal': 0.5})
400 uses in the epoch
  internal cat  53  dog  48  fox  47  owl  44
  web      cat  53  dog  58  fox  45  owl  52
Balance('kind') * Mixture('origin', repeat={'internal': 3}), no epoch_size
6 uses in the epoch
  internal cat   0  dog   1  fox   2  owl   0
  web      cat   1  dog   2  fox   0  owl   0
the same with epoch_size=400
400 uses in the epoch
  internal cat  52  dog  46  fox  45  owl  42
  web      cat  55  dog  61  fox  46  owl  53
```

!!! warning "Absolute terms in a product need `epoch_size`"
    The product of `Balance` with an absolute term is *not* scaled to the number of rows. `Balance`'s
    weights sum to 1 per group, so the epoch above is `4 groups x (a few uses)`, which comes to **6 uses**.
    Whenever you multiply `Balance` by `RepeatFactor`, or by `Mixture` with `repeat` or `count`, set
    `epoch_size`.

### Mixtures

A `Mixture` draws from each of its groups in passes of the group's own: each pass goes through the group's rows once,
in a fresh order, so a small group weighted up repeats while a large one is still in its first pass. Every block of
4,096 samples holds each group's share exactly. `spread=` says where within the block:

- [`forebay.Spread.EVEN`][forebay.Spread], the default, spreads each group as evenly as its share allows, so every
  batch holds its share to within a sample or two. A small group is in every batch.
- `forebay.Spread.RANDOM` places the samples at random within the block, so batches vary around the share, as with
  PyTorch's `WeightedRandomSampler`.

[`forebay.Schedule`][forebay.Schedule] changes the shares at given steps. Each group's pass goes on across the change,
so no sample is skipped or seen twice:

```python
--8<-- "snippets/sampling_mixture.py"
```

```text
even spread:   10 10 10 10 10 10
random spread:  9 13 13 10 16 10
10% owls, then 50% from step 3:  4  4  4 20 20 20
```

A checkpoint loads into a plan whose schedule has the same phases up to the checkpoint's step, so phases after it can
be added or changed during a run. Every phase is a `Mixture(attr, proportion=)` of the same attribute and spread, so
the epoch keeps its length. A plan with a `window`, a `rule` or `batching=` composes its batches from what it reads,
and keeps a mixture's shares over each epoch; a schedule does not apply to it.

## What a batch may hold: rules

Weights decide how often an item is used. A rule decides which items share a batch: one clip per video,
one shape per batch, or K items of each class. A rule needs a pool of items to choose from, so batches
under a rule are composed from a [window plan](shuffle.md#window-plans). Rules are deterministic like
everything else.

| rule | every batch | use |
|---|---|---|
| [`forebay.Distinct(attr)`][forebay.Distinct] | has at most one item per value of `attr` | one clip per video |
| [`forebay.Homogeneous(attr)`][forebay.Homogeneous] | comes from one value of `attr` | buckets: shape, duration, orientation, task |
| [`forebay.PerBatch(attr, k=K)`][forebay.PerBatch] | has `batch / K` values of `attr` with `K` items each | P x K sampling for metric learning |

A rule with no attribute uses the rows' labels. The rule's [policy][forebay.RulePolicy] says what to do
with a use the pool cannot place. `CARRY` (the default) carries it to later batches, `RELAX` places it in
a batch that breaks the rule, and `STRICT` drops it.

```python
--8<-- "snippets/sampling_rules.py"
```

```text
no rule: groups repeat within a batch
  step 0: 11 groups, origins ['internal', 'web'], cat x7 dog x7 fox x2
  step 1: 10 groups, origins ['internal', 'web'], cat x9 dog x4 fox x3
  step 2: 13 groups, origins ['internal', 'web'], cat x12 dog x3 fox x1
Distinct('group'): 16 rows, 16 different groups
  step 0: 16 groups, origins ['internal', 'web'], cat x6 dog x8 fox x2
  step 1: 16 groups, origins ['internal', 'web'], cat x10 dog x4 fox x2
  step 2: 16 groups, origins ['internal', 'web'], cat x10 dog x4 fox x2
PerBatch('kind', k=4) with Balance('kind'): 4 classes x 4 rows
  step 0: 12 groups, origins ['internal', 'web'], cat x4 dog x4 fox x4 owl x4
  step 1: 11 groups, origins ['internal', 'web'], cat x4 dog x4 fox x4 owl x4
  step 2: 12 groups, origins ['internal', 'web'], cat x4 dog x4 fox x4 owl x4
Homogeneous('origin'): one origin per batch
  step 0: 13 groups, origins ['web'], cat x6 dog x7 fox x3
  step 1: 11 groups, origins ['web'], cat x12 dog x2 fox x2
  step 2: 13 groups, origins ['web'], cat x11 dog x4 fox x1
  step 3: 12 groups, origins ['internal'], cat x8 dog x6 fox x2
  step 4: 11 groups, origins ['web'], cat x10 dog x3 fox x2 owl x1
  step 5: 12 groups, origins ['web'], cat x10 dog x3 fox x3
```

Rules combine with weights. `Balance("kind")` decides how often each class is *used* in the epoch, and
`PerBatch("kind", k=4)` decides how those uses are *arranged* into batches. A batch composed in a window
comes from blocks of storage-adjacent rows, so without a rule the classes in a batch follow how the data
is laid out, as the "no rule" lines above show.

Rules have two limits:

- Some rules no batch can satisfy, such as `Distinct("group")` on 20 groups with a batch of 24, or a
  `PerBatch` that needs more values than there are. Under `STRICT` such a rule raises a `ValueError` at
  planning. Under `CARRY` and `RELAX` it warns, and the batches then break the rule. The check counts the
  rows that pass `where`.
- The `k` of `PerBatch` must divide the batch.

The zoo has real examples. [metric_learning](../examples/metric_learning.md) combines `Balance` and
`PerBatch`, like `MPerClassSampler`. [detection_lvis](../examples/detection_lvis.md) combines
`RepeatFactor` with `Homogeneous` over image orientation, like detectron2's aspect-ratio grouping.
[av2_cbgs](../examples/av2_cbgs.md) uses `Balance` with `SUM`, as mmdet3d's CBGS does.

## An explicit order: `order=`

Sometimes the order itself is the point: a curriculum, an order computed by another tool, or a recorded
order to replay. Give it directly as a [`forebay.Order`][forebay.Order], which holds each epoch's sequence
of rows in delivery order, with repeats and omissions allowed. An order replaces `shuffle`, `where`,
`rows`, `weights`, `epoch_size`, `window` and `rule`, and setting any of them with it is an error, so filter,
weight and shuffle inside it. Everything else about the plan stays
the same: steps of `batch` rows, rank slices, [the end of an epoch](model.md#epochs), resume and the plan
view.

```python
--8<-- "snippets/sampling_order.py"
```

```text
steps per epoch: [9, 12]
epoch 0: {'cat': 240, 'dog': 100, 'fox': 0, 'owl': 0}
epoch 1: {'cat': 240, 'dog': 100, 'fox': 100, 'owl': 20}
rows of step 0: [12, 7, 399, 7]
```

`forebay.Order(seq)` uses the same sequence every epoch. `forebay.Order(fn)` calls `fn(epoch, rng, attrs)`
to get each epoch's sequence. `rng` is seeded by `(Plan.seed, epoch)`, and `attrs` are the dataset's
attributes (`forebay.attributes(dataset)`).

The function must depend only on its arguments. Every data-parallel rank calls it on its own, a resumed
run calls it again, and the pipeline calls it ahead of the epoch. A function that reads training state, such
as the latest losses, breaks that. To steer sampling from training, build each epoch's plan from what the
epoch before measured instead ([below](#sampling-steered-by-training)).

The entries are rows: positions in the manifest, as `batch["row"]` and the plan view show them.
[`forebay.row_keys`][forebay.row_keys] gives each row's key, which is the path it was indexed from or its
`id`. `forebay.Order.from_keys` takes keys instead of rows, for orders made outside forebay, and a key that
names no row raises `KeyError`.

On a plan with units, the entries are unit ids: the spans of `Clips(within=)`, or its tiles. An order does not
combine with window plans, rules, `Clips(tile=)` without `within=`, or bucketed batches, because those reorder
units themselves.

A failing or invalid epoch raises on the training thread at the next batch, not inside a source. That covers
an exception, an entry out of range and an empty epoch.

**Cost.** The function runs once per epoch, on your training thread between two batches. It runs one epoch
ahead: when epoch `e` starts, epoch `e + 1` is computed. The sources therefore find each epoch's order ready
and never wait for Python. A random permutation of ImageNet's 1.28M rows takes about 23 ms, once per epoch.
Training throughput matches the built-in shuffle: 15.5k images/s both ways over ImageNet-500 on an
RTX 2060 SUPER with 6 cores. Resuming late in a run calls the function once for each earlier epoch, to count their lengths.

### Sampling steered by training

A plan is fixed before its steps run, so sampling cannot react to a loss within an epoch. Between epochs it
can: build each epoch's plan from what training measured in the epoch before. Curricula by loss and hard
example mining work this way, one epoch behind the losses. The example trains a small classifier on
`data/imb` and weights each row by its mean loss in the previous epoch, so the rows it gets wrong are drawn
more often. Here that moves uses from the plentiful cats to the rare classes:

```python
--8<-- "snippets/sampling_from_losses.py"
```

```text
epoch 0: mean loss 0.96, uses {'cat': 240, 'dog': 100, 'fox': 50, 'owl': 10}
epoch 1: mean loss 0.89, uses {'cat': 144, 'dog': 141, 'fox': 95, 'owl': 20}
epoch 2: mean loss 0.81, uses {'cat': 153, 'dog': 141, 'fox': 69, 'owl': 37}
epoch 3: mean loss 0.69, uses {'cat': 163, 'dog': 130, 'fox': 80, 'owl': 27}
```

- **Every rank builds the same plan.** All-reduce what you measured before computing the weights, as the
  comment in the example says. Ranks that built different plans would read overlapping or missing rows.
- **Each epoch starts a new pipeline.** Its first batch waits for the sources to start, a fraction of a second
  for an image pipeline, and the batches the previous pipeline had read ahead are dropped.
- **Resume from the weights.** Save the epoch and its weights next to the pipeline's `state_dict`. To resume,
  build that epoch's plan from the saved weights, load the state into its pipeline and iterate the pipeline,
  as the example does: it continues from the saved step. `pipe.epoch(e)` would start the epoch again,
  because it runs an iterator of its own.
- **`forebay.Order(fn)` cannot do this.** Its function runs ahead of the epoch, on every rank, and again on
  resume, so it must not read training state.

## Budget batching

A fixed batch size is the wrong choice when items differ greatly in cost, as speech clips of 1 to 30 s
do. [`forebay.Budget`][forebay.Budget] sizes each batch by a budget instead, like Lhotse's
`DynamicBucketingSampler` and NeMo. Pass it as `Plan(batching=)`, with audio units
([`forebay.Spans`][forebay.Spans]) read by a [`forebay.Audio`][forebay.Audio] source. Every batch then holds as many clips of one duration bucket as fit in the budget's `seconds`, and
`Plan.local_batch_size` becomes the cap on clips per batch.

```python
--8<-- "snippets/make_toy_audio.py"
```

```python
--8<-- "snippets/sampling_budget.py"
```

```text
batch of 64   clips per step [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]
              clips x longest clip, seconds: [766.1, 572.2, 380.8, 187.5, 766.1, 572.2, 766.1, 380.8, 187.5, 766.1, 572.2, 380.8]
Budget(60 s)  clips per step [5, 5, 5, 6, 5, 7, 5, 10, 5, 7, 5, 10]
              clips x longest clip, seconds: [58.9, 56.8, 57.6, 53.6, 57.5, 59.8, 58.9, 56.8, 58.5, 58.7, 59.9, 56.5]
steps that hold epoch 0: 19 ; steps(0): 19
0 (5, 94320) lengths [94320, 77280, 93200, 74720, 77120]
1 (5, 90880) lengths [90880, 82000, 79760, 89600, 85120]
2 (5, 92240) lengths [86240, 92240, 79600, 72640, 89760]
```

The padded size of a fixed batch of 64 swings from 187 to 766 seconds of audio. Under the budget it stays
below 60, and the batch size varies instead, from 5 to 10 clips. The options are:

| `Budget(...)` | |
|---|---|
| `seconds` | the budget per batch; `bucket_seconds` gives one budget per bucket instead |
| `buckets` | the duration bounds of the buckets, as `Buckets(seconds=)`; `None` makes one bucket |
| `padded=True` (default) | cost is clips x the longest clip, which is what padding really costs; with `False`, cost is the summed seconds |
| `quadratic=q` | a clip of `d` seconds counts `d + d**2 / q`, for models whose cost grows with length squared |

With `Plan(last=forebay.Last.PARTIAL)` an epoch's leftover queues become partial batches (kohya sd-scripts)
instead of carrying into the next epoch.

Batch sizes vary per step and per rank, because each rank takes its own batch of a step. The plan is as
deterministic and resumable as any other. The budget is a hard ceiling, which makes it a memory bound.
Lhotse can overshoot when the last clip added is the longest, and forebay does not.
[asr_lhotse](../examples/asr_lhotse.md) checks the result against Lhotse's own sampler.

Budgets are audio-only, because image and video batches have a fixed size. `plan.epoch_bounds(e)`,
`plan.steps(e)` and `pipe.epoch(e)` follow the batches the budget packs: the plan view's 19 steps of epoch 0
are the 19 that `plan.steps(0)` counts.
