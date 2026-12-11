# Coding agents

A coding agent can do the two jobs that most forebay adoptions start with: moving an existing loader to
forebay, and making a forebay loader faster. forebay ships both as written procedures, called skills, that the
agent follows step by step. Each skill ends with evidence you can check: a script that compares the old loader
with the new one, or a table of measured speed-ups with what each one changes about the data.

The skills are a Claude Code plugin. Other agents can read the same files.

## Install the plugin

In Claude Code, run:

```text
/plugin install forebay --marketplace patricksnape/forebay
```

This adds two skills:

| Skill | What it does |
|---|---|
| `/forebay:convert-loader` | Turns an existing loader into a forebay pipeline and proves that both deliver the same data. |
| `/forebay:optimize-loader` | Makes a forebay pipeline faster by measurement, and shows you what each speed-up changes about the data. |

You do not have to name a skill. Claude Code picks the right one when your request matches it, for example
"port the loader in `train.py` to forebay". Type the name when you want to be sure.

The agent needs forebay installed in the environment it works in. If forebay is missing, the convert skill
installs it with pip.

For other coding agents, point the agent at [`AGENTS.md`](https://github.com/patricksnape/forebay/blob/main/AGENTS.md)
in the forebay repository. It summarises the model and the rules that prevent most mistakes, and links to both
skills' instructions.

## Convert an existing loader

The convert skill works from any loader you can show it: a torch `Dataset` and `DataLoader`, torchvision, timm,
albumentations, WebDataset, Hugging Face, FFCV, DALI, Lhotse, detectron2, ultralytics or your own code.

### What to ask for

Name the loader and say how the job runs. For example:

```text
Convert the training and evaluation loaders in train.py to forebay.
The job runs on 8 GPUs with a batch size of 128 per GPU.
```

The number of GPUs matters because forebay's `Plan(global_batch_size=)` is the batch over all GPUs, while torch's
`batch_size` is per GPU. The agent reads this from the code when it can, but the code does not always say.

### What the agent does

1. It reads your loader and writes down everything it does: where the data comes from, how labels are numbered,
   the sampler, the batch, and every transform with all its parameters, each with the file and line it came
   from.
2. It indexes your data where it is. Indexing copies nothing and takes seconds.
3. It writes the forebay plan and pipeline.
4. It writes a check script, `check_forebay.py`, that runs both loaders on the same data and compares them.
5. It measures both loaders the same way, giving your original loader its best number of workers.

### What you get back

- The new loader code.
- `check_forebay.py`, which you can run yourself at any time.
- A report: the inventory of your original loader, each check with its numbers, both loaders' speeds on your
  machine, and anything that was not converted, with the reason.

The check script tests what can be tested exactly, and tests the rest against stated tolerances:

| What | How it is compared |
|---|---|
| Rows, labels, class names and splits | Exactly. |
| Pixels, with random augmentation off | Image by image. Expect about one level of difference (on a 0 to 255 scale), because resize filters differ. |
| Random augmentation | By distribution, over thousands of samples. forebay draws its randomness differently from torch, so the two loaders never draw the same crop for the same sample. |
| Shapes, data types, devices and batch keys | Exactly. |
| Failed or skipped samples | Must be zero. |

Read any difference the report lists. Two are expected and harmless. A centre crop can sit up to half a pixel
away from torchvision's, which rounds to whole pixels. `ColorJitter` matches torchvision's v2 transforms on
tensors, but sits about one level from v1 on PIL images. Any other difference is a finding to resolve, not a
tolerance to widen.

### When forebay does not fit

The agent says so rather than forcing a port. The usual reasons are a stream of unknown length with no index,
a sampler that changes within an epoch based on the model's loss, and a few augmentations forebay has no
built-in op for. [Coming from torch DataLoader](migrate-pytorch.md#what-has-no-forebay-equivalent) lists the
details.

## Make a loader faster

### What to ask for

Say what you want to improve and how much the data may change. For example:

```text
Training on this machine seems slow. Make the forebay loader in train.py faster,
without changing what the model trains on.
```

### First, whether the loader is the limit

A faster loader only helps if training waits for data. The agent measures that first, with your real training
step: it runs a few hundred steps, then reads [`explain()`](../concepts/explain.md), which reports how long the
loop waited for data, and `ceiling()`, which reports how fast your step runs when data is free. If the loader
already keeps up, the agent stops and tells you so, with the numbers.

### How far the data may change

Speed-ups come in four tiers. Each one changes the data a little more than the one before:

| Tier | What stays the same | What can change | Examples |
|---|---|---|---|
| 0 | Every batch, bit for bit | Nothing | Thread counts and other runtime settings ([Tuning](../concepts/tuning.md)), CPU cores per GPU |
| 1 | The samples, labels and random draws | Pixel values, by about one level | Where JPEG decoding and resizing run |
| 2 | The dataset and its distributions | The order of samples and which samples share a batch | [Priming](../concepts/priming.md), reading neighbouring rows together ([Shuffling and IO cost](../concepts/shuffle.md)) |
| 3 | Nothing | What the model learns from | Lower resolution, weaker augmentation, a subset of the data |

Tell the agent which tiers it may use. "Without changing what the model trains on" allows tiers 0 to 2. "It
must reproduce my last run exactly" allows tier 0 only. If you do not say, the agent asks. Tier 3 changes your
training recipe, not the loader, so the agent never applies it unless you decide to.

For each change it tries, the agent runs a check that proves the change stayed within its tier. The checks
cover identical batches for tier 0, pixel differences per image for tier 1, and coverage and the mix of labels
per batch for tier 2.

### What you get back

The main result is a table with one row per change tried. Each row gives the change's tier, its measured speed
with your training step, its memory cost, what it changes about the data, and its check result. The agent ends
with the fastest setting in each tier, so you can choose how far to go.

The settings you keep go where your training job loads them:

- a saved tuning file, passed to `to_torch(..., tuning=)`;
- a primed copy of your data, if priming paid off;
- changes to the plan or pipeline, behind a clear switch for any tier you have not chosen yet.

### Measurements take time and a quiet machine

The agent measures each change for at least 20 seconds after a warm-up, repeats it, and compares changes in
interleaved rounds. Other heavy jobs on the machine make these numbers unreliable, so avoid running any while
the agent measures. Some steps take minutes:

- `forebay.tune` takes about 4 minutes on a desktop.
- Priming took about 5 minutes per 50,000 ImageNet images on a 12-core desktop.
- Comparing read layouts over an object store takes about an hour.

[Choosing settings](../concepts/performance.md) explains the same levers, for when you tune by hand.

## Check the results yourself

The skills produce evidence so that you do not have to trust the agent's summary:

- Run `check_forebay.py` yourself, and read its numbers as well as its pass or fail.
- Re-run one measurement from the report on your machine, with nothing else running.
- For a primed dataset, check its size and the pixel comparison in the report before you train on it.

## Working on forebay itself

`AGENTS.md` also has a second part for agents that change the forebay repository: its layout, how to build and
test it, what CI checks, and the design rules a change must follow.
