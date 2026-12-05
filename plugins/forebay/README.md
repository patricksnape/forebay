# forebay plugin for Claude Code

Two skills for coding agents working with [forebay](https://forebay.readthedocs.io/en/latest/), the GPU data
loader:

| Skill | What it does |
|---|---|
| `/forebay:convert-loader` | Turns an existing loader (torch `Dataset`/`DataLoader`, torchvision, timm, albumentations, WebDataset, Hugging Face, FFCV, DALI, Lhotse and others) into a forebay pipeline, and proves the two deliver the same data: rows and labels exactly, pixels within a stated tolerance, random choices by distribution. |
| `/forebay:optimize-loader` | Finds out whether training waits for data, measures where the loader's time goes, and applies forebay's levers (`forebay.tune`, `prime_for`, decode and shuffle choices, cores per GPU) one at a time, keeping each only if a fair re-measurement shows it helps. |

Claude picks the skill from your request ("port this DataLoader to forebay", "why is my forebay loader slow");
you can also call it by name.

## Install

In Claude Code:

```
/plugin install forebay --marketplace patricksnape/forebay
```

or in two steps, `/plugin marketplace add patricksnape/forebay` then `/plugin install forebay@forebay`.
From a shell: `claude plugin marketplace add patricksnape/forebay && claude plugin install forebay@forebay`.

The skills need forebay installed in the project's Python environment (`pip install --pre "forebay[cu13]"`, or
`cu12`, or plain `forebay` without an NVIDIA GPU).

## What is inside

- `skills/convert-loader/`: the workflow, the mapping from torch and other libraries to forebay
  (`reference/mapping.md`), and a verification guide with a runnable worked check (`reference/verify.md`,
  `reference/check_example.py`).
- `skills/optimize-loader/`: the workflow, the levers by symptom and by setup (`reference/levers.md`), the rules
  for measuring a loader fairly (`reference/benchmarking.md`), and a measurement helper (`scripts/measure.py`).

The plugin's version follows forebay's releases.
