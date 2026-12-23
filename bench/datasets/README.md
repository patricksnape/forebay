# Benchmark data: provenance

The benchmarks and the zoo read their data from one root, `~/.cache/claude-scratch` by default
(`zoo/entries.py`, `DEFAULT_ROOT`). This page records how each dataset there was made, so that anyone can
rebuild it and get the same files.

## ImageNet-500/100 (`datasets/in500`)

The image benchmarks' dataset: 100 ImageNet classes, every image of them in ImageNet-500 (below), 19,959 images
in all.

| split | images | classes | per class | size |
|---|---|---|---|---|
| train | 14,959 | 100 | 89 to 187 | 0.8 GB |
| val | 5,000 | 100 | 50 | 0.3 GB |

**Source.** [timm/imagenet-1k-wds](https://huggingface.co/datasets/timm/imagenet-1k-wds) on the Hugging
Face Hub: ImageNet-1k (ILSVRC 2012) as its original JPEGs in WebDataset tars, with each image's class index
(`.cls`). Downloading it needs a Hugging Face account that has accepted ImageNet's terms.

**ImageNet-500** is the step before the subset: every validation shard (50,000 images) and train shards
`0000` to `0119` (150,137 images), with each image resized so that its longer side is at most 500 px (bicubic,
only ever downscaled) and saved as JPEG quality 90, as FFCV's ImageNet recipe stores them. Images go into an
ImageFolder tree, `<split>/folder/<class index, 4 digits>/<original name>.jpg`.

**The subset** keeps the classes whose ImageNet index is a multiple of 10 (0, 10, ..., 990) and every image of
them, relabelled `index // 10`. The labels are therefore 0 to 99 and contiguous: the zoo counts classes by their
folders. ImageNet index `10 * l` is the subset's label `l`.

**Rebuild.** Each step is a subcommand of `bench/datasets/in500.py`. Steps 2 to 5 are deterministic.

```sh
R=~/.cache/claude-scratch/datasets
hf download timm/imagenet-1k-wds --repo-type dataset --local-dir $R/imagenet-1k-wds \
    --include "*validation*" "*train-00[0-9][0-9].tar" "*train-01[01][0-9].tar"    # about 25 GB
python bench/datasets/in500.py folder $R/imagenet-1k-wds $R/in500-full    # 1. ImageNet-500 (10.7 GB)
python bench/datasets/in500.py subset $R/in500-full $R/in500             # 2. the subset's folders
python bench/datasets/in500.py lance $R/in500                            # 3. the Lance copies and their manifests
python bench/datasets/in500.py spdl $R/in500                             # 4. SPDL's file list and tree
python bench/datasets/in500.py ffcv $R/in500 $R/zoo FFCV_PYTHON          # 5. the FFCV betons (FFCV's environment)
python bench/datasets/in500.py digest $R/in500                           # compare with the digests below
```

Afterwards `in500-full` and `imagenet-1k-wds` can be deleted.

| file | what |
|---|---|
| `in500/{train,val}/folder` | the ImageFolder trees (step 2) |
| `in500/{train,val}/lance` | Lance datasets (`id`, `source`, `image` as a blob, `label`, `width`, `height`), rows in a random order: the sorted file list permuted by `numpy.random.default_rng(0)` (step 3) |
| `in500/val/lance-sorted` | the same, in ImageFolder order (step 3) |
| `in500/val/flist-sorted.txt`, `in500/val/spdl-tree` | SPDL's inputs: absolute paths in ImageFolder order, and ImageNet's `val/<WordNet id>/<name>.JPEG` layout as symbolic links (step 4) |
| `zoo/ffcv/in500-jpg500.beton` | train, JPEG as stored (`--max-res 500 --compress 1.0`) (step 5) |
| `zoo/ffcv/in500-p50-256.beton` | train, FFCV's speed recipe: at most 256 px, half the images raw (`--max-res 256 --compress 0.5`) (step 5) |
| `zoo/in500-index`, `zoo/in500-*-primed*` | forebay's index of the train folder and the primed copies: each zoo `bench.py`, `bench/train/contention.py` and `bench/train/multigpu.py` makes the one it reads when its directory is absent (`forebay.index.files(..., fields_from_path=forebay.index.PARENT)`, `forebay.priming.prime_for` of its own pipeline) |

**On the local S3 store** (the benchmarks' stand-in for a remote store), `s3://bench/in500/val/lance` is the
val Lance copy, uploaded without its manifest and indexed where it lies:

```sh
aws --endpoint-url $EP s3 sync --exclude "_forebay/*" $R/in500/val/lance s3://bench/in500/val/lance
python -c "import forebay; forebay.index.lance('s3://bench/in500/val/lance', 's3://bench/in500/val/lance', endpoint='$EP')"
```

**Digests** (`in500.py digest`, the sha256 of `sha256sum`-style lines sorted by path):

| split | files | digest |
|---|---|---|
| train | 14,959 | `1e3f430484b10ad6aaccaa4936a347eda02750d9addf469fee588ca26633cc4a` |
| val | 5,000 | `d941ec60867b16b55256bad391573d5f15635a88282c900bda6fdcfdcbdbc86d` |

The subset is small enough to sit in the page cache. A benchmark of cold reads runs it under `bench/cold.py`,
which evicts the files and caps how much of them may be cached (below).

## RwSa checkout (`rwsa-local/repo`)

The `landmarks_rwsa` zoo entry's reference loader imports RwSa's own dataset code. The checkout is
[ca-joe-yang/regression-without-softarg](https://github.com/ca-joe-yang/regression-without-softarg) at
`b391d21aae976fdeecbc22285aae8702faecd00e`, with patches that keep its data pipeline as published and add `OLPCR_FAST_LABELS=1`: bit-identical
label maps without the work on all-zero maps. The patches are `patch_repo()` in the olp-cr project's
`probes/rwsa/rwsa_train.py`, with its `fast_labels.py`:

```python
import sys; sys.path.insert(0, "probes/rwsa")
import rwsa_train
rwsa_train.DST = "~/.cache/claude-scratch/rwsa-local/repo"    # (expanded)
rwsa_train.patch_repo("<checkout of regression-without-softarg at b391d21>", "probes/rwsa")
```

`python zoo/landmarks_rwsa/check.py ...` passes against it with no failures.

## Token corpus (`tokbench/full`)

The token-loader benchmark (`bench/tokens/bench.py`) reads a synthetic corpus: 2,147,483,648 uint16 ids (4 GiB)
uniform over a 50,257-id vocabulary, in documents of log-normal length (median about 600 ids, each ending in id
0), all from `numpy.random.default_rng(0)`. Loaders read bytes, so the values do not change the measurements;
the sizes do. `bench/tokens/corpus.py` writes it as one Megatron shard (also nanoGPT's raw `.bin`), converts it
for LitData (`litdata.optimize`, `TokensLoader`) and Mosaic Streaming (MDS samples of 2049 consecutive ids), and
indexes it for forebay:

```sh
python bench/tokens/corpus.py ~/.cache/claude-scratch/tokbench/full     # (--tokens, --seq to change them)
```

The rebuild is exact: the same command writes the same bytes.

## Cold reads: `bench/cold.py`

A dataset smaller than RAM ends up in the page cache, and a benchmark then measures memory instead of the disk.
`bench/cold.py` evicts the dataset's files (`posix_fadvise(DONTNEED)`, which needs no root) and runs the command
in a `systemd-run --user` unit whose `MemoryMax` is the process's own peak plus the cache allowed, with no swap.
The page cache counts against the unit's memory, so re-reads past the cap go to the disk as they would for a
dataset larger than RAM.

```sh
python bench/cold.py --evict ~/.cache/claude-scratch/datasets/in500/train --memory 6G -- python zoo/run.py ...
```
