# Sampling and balance

A plan decides *what* an epoch holds: which rows, how often each, and what a single batch may contain.
Those are three separate questions, answered by three arguments of [`forebay.Plan`][forebay.Plan]:

| question | argument | example |
|---|---|---|
| which rows take part? | `where=` | `"split == 'train' and quality > 0.3"` |
| how often is each used? | `weights=`, `epoch_size=` | `forebay.Balance("label")` |
| what may one batch hold? | `rule=` | `forebay.PerBatch("label", k=4)` |
| all of it, spelled out per epoch | `order=` | `forebay.Order(curriculum)` ([below](#an-explicit-order-order)) |

All three are planned ahead, like everything else in a plan: nothing is read to evaluate them, they are
deterministic, resume is exact, and [`Pipeline.plan_view`][forebay.Pipeline.plan_view] shows their effect
without a GPU. The examples on this page use that: they build a pipeline, plan one epoch and count.

The toy data is an imbalanced set of 400 tiny images: four classes (`kind`: cat 240, dog 100, fox 50, owl
10), an `origin` (`web` or `internal`), a `group`, a numeric `quality` and a tags column `objects`.

```python
--8<-- "snippets/make_toy_imbalanced.py"
```

## What is an item

By default an item is a row of the dataset: an image, an audio clip, one record. For video, one row is
one video, so which *clips* are drawn is a second question, answered by `Plan(units=)`:

| `units=` | an item is | use |
|---|---|---|
| `None` | a whole video (a random clip inside it) | one clip per video per epoch |
| [`forebay.Segments(len, stride)`][forebay.Segments] | a `len`-second span every `stride` seconds of every video | long videos weigh more |
| [`forebay.UnitTable`][forebay.UnitTable] | an explicit `(video, start, end)` | scenes, events, test-time multi-view ([`UnitTable.multiview`][forebay.UnitTable.multiview]) |
| [`forebay.Intervals(set)`][forebay.Intervals] | an interval of an annotation set | captions, actions, tracks |
| [`forebay.Windows(seconds, stride, within=)`][forebay.Windows] | fixed windows over each video, or over each interval of a set | windows of annotated actions |

With units, `where`, `weights` and `rule` are over *units*: a unit has its video's attributes, its
interval's columns, `seconds` (its length) and `row` (its video, as a category: `Distinct("row")` puts
at most one unit of a video in a batch). The video side of this is in the [video guide](../guides/video.md).
Everything below applies to images, audio and units alike; "row" means "item".

## Attributes

`where`, weight terms and rules refer to **attributes**: per-item values that come from the dataset's own
columns and from [annotations](../guides/annotations.md). Each has a kind:

| kind | holds | groups by |
|---|---|---|
| category | strings or ints, stored as codes with their names | value |
| numeric | numbers (NaN is missing) | integer-valued numerics group by value; others can only be used by `Weight` and `where` |
| tags | several categories per item (a list, or a separated string) | each tag |

`pipe.attributes()` lists them. `batch` carries them with [`Pipeline.fields`][forebay.Pipeline.fields],
and `plan_view(columns=[...])` joins them to the plan.

## Which rows: `where`

`where` is a string expression over attributes. It is parsed, not evaluated: only comparisons, `and` /
`or` / `not`, `in` / `not in`, arithmetic, and the functions `abs()` and `isnan()` are allowed, anything
else raises `ValueError`. Categories compare by name (`kind == 'cat'`) or code, and tags by membership
(`'ball' in objects`, or `objects == 'ball'`). Rows that fail it have zero uses; if none passes, building
the plan raises.

```python
forebay.Plan(ds, where="split == 'train' and quality > 0.3")
forebay.Plan(ds, where="kind in ['dog', 'fox'] or 'ball' in objects")
```

## How often: weights and the epoch

Every row has an *expected number of uses per epoch*. No weights: 1 for rows that pass `where`, 0 for the
rest. Weights change that, and the **epoch size** (the sum of the uses) is then:

1. `epoch_size`, if you give it: the weights only say how to split that many uses;
2. otherwise, if a term fixes absolute uses (`RepeatFactor`, `Mixture(repeat=)` or `Mixture(count=)`),
   what those terms sum to;
3. otherwise, the number of rows that pass `where`: relative terms redistribute uses, they do not add any.

A plain `Sequence[float]` as `weights=` is the same thing written out: expected uses per video (0.5: every
other epoch on average; 3: three clips per epoch).

The count of steps follows: `epoch_size / batch`, rounded up, and the last step of an epoch holds the
first items of the next ([Epochs](model.md#epochs)). The tables below count each epoch's own uses.

## Weight terms

| term | weight of a row | what it is for |
|---|---|---|
| [`forebay.Balance(attr, alpha=0)`][forebay.Balance] | `n_g ** (alpha - 1)` for its group of size `n_g`, so group `g`'s share of uses is `~ n_g ** alpha` | alpha 0: every group equally often; 1: as stored; 0.5: temperature sampling |
| [`forebay.Mixture(attr, proportion= / repeat= / count=)`][forebay.Mixture] | exactly one of: shares of the epoch per group, expected uses of each row of a group, uses of the whole group | name the groups you care about, leave the rest |
| [`forebay.RepeatFactor(attr, thresh)`][forebay.RepeatFactor] | `max(1, sqrt(thresh / f))`, `f` the share of rows with the value | LVIS repeat-factor sampling: rare classes repeated, nothing dropped |
| [`forebay.Weight(attr)`][forebay.Weight] | the numeric attribute (NaN counts as 0) | quality scores, importance weights |

`Balance` and `Mixture(proportion=)` are *relative*: they redistribute a fixed number of uses.
`RepeatFactor` and `Mixture(repeat=, count=)` are *absolute*: they add uses (a rare row repeated is an
extra use, not a use taken from another row).

Here is what each does to the class distribution, planned and counted without reading an image:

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

Read the rows: `Balance` keeps the epoch at 400 uses and moves them toward the rare classes (an owl is now
used 10 times as often as stored); `RepeatFactor` keeps every cat and adds uses of the rare classes, so the
epoch grows to 432 uses (11 steps; 8 of the last step's 40 slots are the next epoch's); `Mixture(repeat=)`
is the same with the factor you choose. With `epoch_size=800` the same `Balance` weights are spread over
twice as many uses. Under `Balance` the 10 owls are each drawn ten times.

A numeric weight does the same for a continuous attribute. Rows of weight 0 are excluded, and a heavily
weighted row is used more than once, so fewer different rows are seen:

```python
--8<-- "snippets/sampling_weight.py"
```

```text
as stored                   400 uses, 400 different rows, mean quality 0.50
Weight('quality')           400 uses, 304 different rows, mean quality 0.66
where='quality > 0.5'       207 uses, 207 different rows, mean quality 0.75
```

### Tags

An item with several tags belongs to several groups. `Balance(multi=)` and `RepeatFactor` say how that is
resolved. `Balance` with `forebay.Multi.RAREST` (default) weights an item by its rarest tag; `forebay.Multi.SUM`
sums over its tags, so every tag gets an equal share of draws spread over the items that contain it
(mmdet3d's CBGS: [av2_cbgs](../examples/av2_cbgs.md)); items without tags get weight 0 under `SUM`.
`RepeatFactor` takes the largest factor over an item's tags, as detectron2 does
([detection_lvis](../examples/detection_lvis.md)). `Mixture` is over categories only: tags are ambiguous
and it raises.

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
`RAREST` weights each image by its rarest tag, so the common tags that ride along rise too (`ball` from 117
to 160 uses); the classes end up near, not at, equal shares.

### Multiplying terms

Terms multiply, per row, and the product is then scaled to the epoch size:

```python
forebay.Plan(ds, weights=forebay.Balance("kind") * forebay.Mixture("origin", proportion={"internal": 0.5}))
```

This is a product of two per-row weights, not a joint constraint, so the result balances both
attributes only as far as the data allows:

```python
--8<-- "snippets/sampling_product.py"
```

```text
as stored
400 uses in the epoch
  web      cat 180  dog  78  fox  39  owl   8
  internal cat  60  dog  22  fox  11  owl   2
Balance('kind') * Mixture('origin', proportion={'internal': 0.5})
400 uses in the epoch
  web      cat  51  dog  54  fox  52  owl  53
  internal cat  53  dog  46  fox  48  owl  43
Balance('kind') * Mixture('origin', repeat={'internal': 3}), no epoch_size
6 uses in the epoch
  web      cat   1  dog   1  fox   0  owl   1
  internal cat   1  dog   0  fox   2  owl   0
the same with epoch_size=400
400 uses in the epoch
  web      cat  51  dog  54  fox  53  owl  56
  internal cat  53  dog  46  fox  46  owl  41
```

!!! warning "Absolute terms in a product need `epoch_size`"
    The product of `Balance` with an absolute term is *not* scaled to the number of rows. `Balance`'s
    weights sum to 1 per group, so the epoch above is `4 groups x (a few uses)`: **6 uses**. Whenever you
    multiply `Balance` by `Mixture(repeat=)`, `Mixture(count=)` or `RepeatFactor`, set `epoch_size`.

## What a batch may hold: rules

A rule constrains each batch by an attribute. It needs a pool of items to choose from, so rules are
composed from a window plan ([`forebay.Window`][forebay.Window]): blocks of storage-adjacent rows are read
whole into a resident pool, batches are composed from it, and a read can serve a row several times
([Shuffling and IO cost](shuffle.md#window-plans)). Rules are deterministic like everything else.

| rule | every batch | use |
|---|---|---|
| [`forebay.Distinct(attr)`][forebay.Distinct] | has at most one item per value of `attr` | one clip per video |
| [`forebay.Homogeneous(attr)`][forebay.Homogeneous] | comes from one value of `attr` | buckets: shape, duration, orientation, task |
| [`forebay.PerBatch(attr, k=K)`][forebay.PerBatch] | has `batch / K` values of `attr` with `K` items each | P x K sampling for metric learning |

`attr=None` means the rows' labels. [`policy=`][forebay.RulePolicy] says what to do with a use the pool
cannot place: `CARRY` (default) carries it to later batches, `RELAX` places it in a batch that breaks the
rule, `STRICT` drops it.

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

Rules combine with weights: `Balance("kind")` decides how often each class is *used* in the epoch,
`PerBatch("kind", k=4)` decides how they are *arranged* into batches. A batch composed in a window comes
from blocks of storage-adjacent rows, so without a rule the classes in a batch follow how the data is laid
out (the "no rule" lines above).

Limits:

- A rule that no batch can satisfy (`Distinct("group")` on 20 groups with a batch of 24, or a `PerBatch`
  needing more values than there are) raises a `ValueError` at planning under `STRICT`, and warns under
  `CARRY` and `RELAX`, whose batches then break the rule. The check counts the rows that pass `where`.
- `PerBatch(k=)` must divide the batch.

The zoo has the real thing: [metric_learning](../examples/metric_learning.md) (`Balance` + `PerBatch`, as
`MPerClassSampler`), [detection_lvis](../examples/detection_lvis.md) (`RepeatFactor` + `Homogeneous` over
image orientation, as detectron2's aspect-ratio grouping) and [av2_cbgs](../examples/av2_cbgs.md)
(`Balance(multi=SUM)`, mmdet3d's CBGS).

## An explicit order: `order=`

When the order itself is the point (a curriculum, an order computed by another tool, a recorded order to
replay), give it directly: [`forebay.Order`][forebay.Order] holds each epoch's sequence of rows, in delivery
order, repeats and omissions allowed. It replaces `shuffle`, `where`, `weights` and `epoch_size` (filter,
weight and shuffle inside it); everything else about the plan stays: steps of `batch` rows, rank slices,
[`last=`](model.md#epochs), resume and `plan_view`.

```python
--8<-- "snippets/sampling_order.py"
```

```text
steps per epoch: [9, 12]
epoch 0: {'cat': 240, 'dog': 100, 'fox': 0, 'owl': 0}
epoch 1: {'cat': 240, 'dog': 100, 'fox': 100, 'owl': 20}
rows of step 0: [12, 7, 399, 7]
```

`forebay.Order(seq)` is the same sequence every epoch; `forebay.Order(fn)` calls `fn(epoch, rng, attrs)` for each
epoch's. The function must depend only on its arguments, because every data-parallel rank calls it on its
own, a resumed run calls it again, and the lanes call it ahead of the epoch: `rng` is seeded by
`(Plan.seed, epoch)` and `attrs` are the dataset's attributes (`pipe.attributes()`). A function that
reads training state (the latest losses) breaks that; to steer sampling from training, change the order
between runs or epochs from data you saved, so the function stays a function of the epoch.

The entries are rows: positions in the manifest, as `batch["row"]` and `plan_view` show them.
[`forebay.row_keys(ds)`][forebay.row_keys] gives each row's key (the path it was indexed from, or its `id`),
and `forebay.Order.from_keys(...)` takes keys instead of rows, for orders made outside forebay; a key that
names no row raises `KeyError`. On a plan with `units=` the entries are unit ids: indexes into a
[`UnitTable`][forebay.UnitTable] (with `attrs` per unit: its video's attributes and the table's `row`,
`start`, `end`) or the units of `Intervals` / `Windows`. An order does not combine with window plans,
rules, `Segments` or bucketed batches, which reorder units themselves.

A failing or invalid epoch (an exception, an entry out of range, an empty epoch) raises on the training
thread at the next batch, not inside a lane.

**Cost.** The function runs once per epoch, on your training thread between two batches, one epoch ahead
(when epoch `e` starts, epoch `e + 1` is computed), so the lanes find each epoch's order ready and never wait
for Python. A random permutation of ImageNet's 1.28M rows takes about 23 ms once per epoch. The training
throughput is that of the built-in shuffle: 15.5k images/s both ways over ImageNet-500 on this machine.
Resuming late in a run calls the function once per earlier epoch to count their lengths.

## Budget batching

A fixed batch size is the wrong thing when items differ greatly in cost: speech clips of 1 to 30 s, for
one. [`forebay.Budget`][forebay.Budget] (Lhotse's `DynamicBucketingSampler`, NeMo) sizes each batch by a budget
instead. Pass it to `Pipeline.audio(budget=)`: every batch holds as many clips of one duration bucket as
fit in `seconds`, and `Plan.batch` becomes the cap on clips per batch.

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
steps that hold epoch 0: 19 ; len(pipe): 2
0 (5, 94320) lengths [94320, 77280, 93200, 74720, 77120]
1 (5, 90880) lengths [90880, 82000, 79760, 89600, 85120]
2 (5, 92240) lengths [86240, 92240, 79600, 72640, 89760]
```

The padded size of a fixed batch of 64 swings from 187 to 766 seconds of audio; under the budget it stays
below 60 and the batch size varies instead (5 to 10 clips). The options:

| `Budget(...)` | |
|---|---|
| `seconds` | the budget per batch; `bucket_seconds` gives one budget per bucket instead |
| `padded=True` (default) | cost is clips x the longest clip (what padding really costs); `False`: the summed seconds |
| `quadratic=q` | a clip of `d` seconds counts `d + d**2 / q`, for models whose cost grows with length squared |
| `flush_epochs=True` | an epoch's leftover queues become partial batches (kohya sd-scripts) instead of waiting for their bucket to fill |

Batch sizes vary per step and per rank (each rank takes its own batch of a step); the plan is as
deterministic and resumable as any other. The budget is a hard ceiling, which makes it a memory bound:
Lhotse can overshoot when the last clip added is the longest; forebay does not. The check against Lhotse's
own sampler is in [asr_lhotse](../examples/asr_lhotse.md).

Limits: Budget is audio-only (the image and video lanes have a fixed batch), and **`epoch_bounds`,
`steps_per_epoch`, `len(pipe)` and `pipe.epoch(e)` do not know about it**: the output above has 19 steps
in epoch 0, `len(pipe)` says 2 (it divides the epoch by `Plan.batch`). Use `plan_view` to count steps.
