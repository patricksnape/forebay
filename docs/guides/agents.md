# Coding agents

The Forebay plugin gives a coding agent three sets of instructions,
called skills. Choose one based on what already works in your project.

| What you want to do | Skill | What to check afterwards |
|---|---|---|
| Replace an existing data loader | `/forebay:convert-loader` | The new pipeline delivers the same samples, labels and transforms. |
| Use a Forebay pipeline in your training loop | `/forebay:integrate-trainer` | Each rank gets its share of the batch and a restart picks up at the next step. |
| Find out why training waits for data | `/forebay:optimize-loader` | Training gets faster on your machine and the data still meets your requirements. |

## Install the plugin

Run this command in Claude Code.

```text
/plugin install forebay --marketplace patricksnape/forebay
```

You can name a skill or describe the task in your own words. If you use a
different agent, point it to [`AGENTS.md`](https://github.com/patricksnape/forebay/blob/main/AGENTS.md).
It links to the instructions for all three skills. Check that the agent can
[import Forebay](../getting-started/install.md#check-the-install) in the
environment where your training job runs.

## Convert an existing loader

### What to ask for

Name the loader, the training script and the size of each process's batch.

```text
Convert the training and evaluation loaders in train.py to Forebay.
The job runs on 8 GPUs with a batch size of 128 per GPU.
```

In this example, the global batch contains 1,024 samples. A PyTorch
`DataLoader` on each GPU reads 128. The Forebay plan needs
`global_batch_size=1024` to give each GPU 128 samples per step.

### What the agent does

1. Reads your loader, including its data sources, class numbering, splits,
   sampler and transforms.
2. Chooses how to [index or write the dataset](ingest.md) and builds a plan
   and pipeline.
3. Writes `check_forebay.py` to compare the two loaders on the same data.
4. Measures their speeds under the same conditions.

### What you get back

Alongside the loader and check script, the agent reports the results and
any differences it could not resolve. Check how the comparison was made.

| What to compare | What to look for |
|---|---|
| Rows, labels, class names and splits | Exact agreement on membership. Compare order with shuffling disabled. |
| Pixels with random augmentation off | Differences per image, with a stated tolerance for decoding and resize filters. |
| Random transforms | Similar distributions over many samples. Two libraries can choose different crops for one image. |
| Shapes, data types, devices and batch keys | Agreement with the training code. |
| Failed or skipped samples | Investigate any nonzero counts before trusting the comparison. |

### When Forebay does not fit

An unindexed stream of unknown length or a sampler that changes with
the model's loss during an epoch may need a different approach. See
[what has no Forebay equivalent](migrate-pytorch.md#what-has-no-forebay-equivalent)
and [Bring your own loader](custom-loaders.md).

## Connect a pipeline to a trainer

If you already have a Forebay pipeline, tell the agent which trainer
runs it and how to restart the job.

```text
Use the pipeline in data.py with the Lightning trainer in train.py.
Check validation on one and two ranks and resume from a mid-epoch checkpoint.
```

The integration skill follows the [training framework examples](trainers.md).
It passes the rank, world size and device to Forebay and checks that the
trainer does not split the data a second time. It also saves the pipeline's
position with the model and optimiser.

Look for the following checks in the report.

- **Training.** The rows from both ranks together match the single-rank
  batch. The number of samples per optimiser step agrees with the old
  loader. Each process gets its tensors on the intended device.
- **Resume.** After starting a new process from the checkpoint, the next
  row IDs agree with the uninterrupted run.
- **Validation.** Every item contributes once, including the last partial
  batch. The combined metric agrees with a single-rank pass.

You can check the [division of rows](multi-gpu.md#see-which-images-each-rank-gets)
on two CPU processes. To check device placement and training speed, use
the hardware that runs the job.

## Make a loader faster

### What to ask for

Say which results need to stay the same.

```text
Find out whether training in train.py waits for data. Try faster settings
that reproduce every batch exactly, including the pixels.
```

### Is the loader limiting training? { #first-whether-the-loader-is-the-limit }

The agent measures the training step with data already available using
[`pipe.ceiling(step)`](../concepts/explain.md#the-ceiling). It then runs the
training loop and checks [`pipe.explain()`](../concepts/explain.md#explain)
on the same pipeline. If the loader keeps up, the report shows how close
the training rate is to that ceiling.

### How much can the data change? { #how-far-the-data-may-change }

The skill groups changes into four tiers. The request above allows only
tier 0. If a different sample order is acceptable, say so.

| Tier | What can change | Examples | What to check |
|---|---|---|---|
| 0 | Runtime settings | [Thread counts](../concepts/tuning.md) and CPU placement | Identical batches |
| 1 | Pixel values within a tolerance | JPEG decoding or resize device | Same samples, labels and random draws, with pixel differences measured per image |
| 2 | Sample order, batch composition and sometimes pixels | [Priming](../concepts/priming.md) or [grouping nearby reads](../concepts/shuffle.md) | Coverage, label mix and, for primed images, pixel differences |
| 3 | The training recipe | Lower resolution, weaker augmentation or fewer samples | Decide explicitly whether to change the experiment |

### What you get back

The report lists the training rate, memory use and data checks for each
change. Choose the fastest setting that passes the checks you need.
The agent can save a tuning file, prepare a primed dataset or update the
plan. [Choosing settings](../concepts/performance.md) shows how to interpret
the measurements.

### Compare speeds on a quiet machine { #measurements-take-time-and-a-quiet-machine }

Other jobs can change the result. The agent warms up the pipeline and
alternates repeated measurements of the configurations being compared.
Allow at least 20 seconds per measurement after warm-up, plus time to
prepare any primed copies.

## Check the results yourself

Run `check_forebay.py` after a conversion. For a trainer integration,
compare the row IDs immediately before and after a restart with the
same steps in an uninterrupted run. If you changed settings for speed,
repeat one measurement with the real training step. For a primed
dataset, also check its size and the pixel comparison.

## Working on Forebay itself

The second part of [`AGENTS.md`](https://github.com/patricksnape/forebay/blob/main/AGENTS.md)
covers the repository layout, builds, tests and design rules for contributors.
