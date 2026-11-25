# Loader zoo

Canonical data loaders from other frameworks and papers, each next to the forebay pipeline that
does the same job, with a check that they agree. The point is coverage: an entry that cannot be
written in forebay, or only approximately, is a gap to close in forebay.

Each entry `<domain>/`:
- `README.md`: the canonical loader, its exact semantics (with source links), the forebay spec,
  what the check compares, and the gaps found;
- `reference.py`: the canonical loader itself when installable, else a faithful port of the parts
  that decide what is loaded (sampler, batching, transforms), citing the source lines;
- `forebay_loader.py`: the forebay pipeline;
- `check.py`: equivalence. Exact batches where both are deterministic; otherwise distribution
  tests (per-class rates, bucket histograms, crop statistics) at stated tolerances.

Run an entry: `python zoo/<domain>/check.py <dataset> [...]` (each README gives the data).
Plan and gap matrix: claude-notes zoo-plan-2026-11-25.md.

## Throughput (bench.py per entry)
Every entry also measures three loaders delivering the same batch to the GPU (zoo/_bench.py):
1. the canonical loader (its framework's own pipeline, torch DataLoader at its best num_workers);
2. forebay on the data as-is ("don't change your data, just load it": indexed in place, defaults);
3. forebay baked for the pipeline (bake_for) and tuned for the machine (fb.tune).

| entry | canonical | forebay as-is | baked + tuned |
|---|---|---|---|
| clip_wds (COCO wds, B 256, 12 cores, 8 GB GPU) | 871/s (open_clip wds, 8 workers) | 3,686/s (x4.2) | 5,026/s (x5.8) |
| metric_learning (ImageNet-500 train, 64 x 4, B 256) | 1,523/s (PML + ImageFolder, 12 workers) | 11,405/s (x7.5) | 12,566/s (x8.3; JPEG chosen by measurement) |
