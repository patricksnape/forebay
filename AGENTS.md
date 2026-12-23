# AGENTS.md

forebay is a GPU data loader for training: a Rust engine with a Python API. It plans every read ahead of the
step, decodes and augments whole batches on native threads and GPU kernels, and hands them to PyTorch, JAX or
NumPy. Documentation: https://forebay.readthedocs.io/en/latest/

This file has two parts. **Using forebay** is for agents writing or changing forebay loaders in a training
project. **Working on forebay** is for agents changing this repository.

## Using forebay

### Skills

The Claude Code plugin in [plugins/forebay](plugins/forebay/README.md) has the two workflows in full. Install
it with `/plugin install forebay --marketplace patricksnape/forebay`. Other agents can read the same files:

- **Converting an existing loader** (torch `Dataset`/`DataLoader`, torchvision, timm, WebDataset, FFCV, DALI and
  others): [convert-loader/SKILL.md](plugins/forebay/skills/convert-loader/SKILL.md). A conversion is finished
  when a check shows both loaders deliver the same data:
  [reference/verify.md](plugins/forebay/skills/convert-loader/reference/verify.md).
- **Making a forebay loader faster**: [optimize-loader/SKILL.md](plugins/forebay/skills/optimize-loader/SKILL.md).
  First find out whether training waits for data, then change one thing at a time and re-measure fairly.
- **Wiring forebay into a trainer** (a plain loop, Lightning, Fabric, Accelerate, the Transformers `Trainer`, TRL,
  FSDP or DeepSpeed, Megatron-style loops, Keras, JAX):
  [integrate-trainer/SKILL.md](plugins/forebay/skills/integrate-trainer/SKILL.md). It is finished when its checks
  pass on one and two ranks: sharding, resume, evaluation coverage and devices.

### The model in a few lines

```python
import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
indexed = forebay.index.files("data/ds", "data/images/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER)  # nothing copied
plan = forebay.Plan(indexed.dataset, global_batch_size=256, seed=0)       # every step's samples, from the seed
pipe = (forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))  # sources: decode an image, read a column
        .transform(forebay.RandomResizedCrop(224), forebay.HFlip(),       # torchvision's transforms, in order
                   forebay.Normalize(MEAN, STD))
        .to_torch("cuda:0"))
for step, batch in pipe.epoch(0):                                         # batch: a dict, already on the GPU
    loss = model(batch["image"], batch["label"])
```

The plan says what one sample is and which samples each step gets, from the dataset's manifest alone:
`Plan(units=forebay.Rows() | Clips(...) | Spans(...) | Boxes(...) | TokenWindows(n))` (rows, clips of video,
spans of audio, boxes of volumes, token windows) and `Plan(batching=forebay.Buckets(...) | forebay.Budget(...))`.
`plan.steps(e)`, `plan.samples(e)` and `plan.view(steps=)` need no sources. Each source reads one column at the
plan's addresses: `forebay.Image`, `Video`, `Audio`, `Tokens`, `Text`, `Tensor`, `Fields`, `Bytes`, `Python`; a
source that cannot read the plan's units raises naming the `units=` it needs. A source's `name=` is its batch key
(an image's or tensor's column, `"video"`, `"audio"`, `"tokens"` by default); two sources of one key raise, so
several cameras each take a `name=`.

### Rules that prevent most mistakes

- `Plan(global_batch_size=)` is the batch over all ranks: `batch_size * world_size` of a torch loader. Pass the
  data-parallel layout as `Plan(world_size=, rank=)`.
- A batch is a **dict**: the sources' tensors (`image`, `label`, ...) already on the output device and ready on the
  current CUDA stream, and metadata on the host (`row`, `position` and `epoch` as int64 NumPy arrays, `failures` as
  a count). No `.cuda()`, no `pin_memory`.
- Randomness is drawn per sample from the seed and its draw key, `batch["draw"]`: its position, so every use is
  augmented afresh, unless `Plan(draws=forebay.Draws.PER_EPOCH / PER_ROW)` makes a row's repeats exact. The same
  seed gives the same batches on any machine, thread count or rank layout (pixels can differ slightly between CPU
  and GPU decoders). Never put a random torchvision transform in `.map`: on a batch it draws one set of parameters
  for every sample.
- Images arrive as uint8 RGB. For 16-bit, float or multi-band images (TIFF, PNG, JPEG 2000) read them with
  `forebay.Image(pixels=forebay.Pixels(channels=None, dtype=forebay.DType.UINT16))`: such columns take the sizing
  transforms, `HFlip` and a per-channel `Normalize`, not the colour augmentations.
- `.transform` ops run in a fixed order (geometric, RandAugment, colour, blur, noise, Normalize, erasing); list
  them in that order.
- A follower column (a mask, depth, flow, points, boxes) is declared on its source, as
  `forebay.Tensor("mask", role=forebay.Role.MASK, belongs_to="image")`, and moves with the image's geometry.
- `forebay.Python(fn)` runs your per-sample Python on threads under the GIL: an escape hatch for one missing op, not
  the main path.
- `for step, batch in pipe` (`pipe.steps()`) never ends; `pipe.epoch(e)` is one epoch; `plan.steps(e)` counts
  its steps. Evaluation plans use
  `last=forebay.Last.PARTIAL` and `.to_torch(device, max_failures=0)`, or `on_failure=forebay.OnFailure.ZERO` with the
  metric masked by `batch["valid"]`. `pipe.failed_samples()` says what failed, where and why.
- A trainer that takes a data loader (Lightning, the Transformers `Trainer`) gets `forebay.Epochs(pipe)`: one
  epoch per pass, `len`, `set_epoch`, and the epoch and position as checkpoint state (the Transformers `Trainer`
  wants `length=forebay.EpochLength.LEFT`: the steps left after a resume).
- Resume with `pipe.state_dict()` / `load_state_dict()` saved alongside the model. `state_dict()` reports the
  progress of the loop being consumed, `pipe.epoch(e)` included, and after `load_state_dict()` the epoch that holds
  the saved step continues from it.
- Runtime knobs (threads, look-ahead, staging, IO) live in `forebay.Tuning` and never change the data. Measure
  them per machine with `forebay.tune(pipe.to_torch(device))` and save the result.
- `pipe.explain()` after a few hundred steps of real training says whether the loop waited for data and what to
  change. `pipe.ceiling(train_step)` says how fast the step could go with free data.
- Any sample can be seen before training reaches it. A sample's position is its absolute index in the plan's
  stream (`batch["position"]`); in a plain plan its step is `position // plan.global_batch_size`.
  `pipe.positions_of(row, epochs=)` says where a row is delivered, and `pipe.item_at(position)` /
  `pipe.batch_at(step)` make the sample or batch exactly as training will get it (same samples, same random
  draws), the last epoch included.
- forebay logs to standard error at level info: a few lines per run, the speed every minute and a summary per epoch. `forebay.log.set_level(forebay.log.Level.DEBUG)` adds each
  failed sample and retried request; `forebay.log.set_sink(forebay.log.File(path))` moves the log.
- `pipe.resources()` before training lists what the pipeline will hold (host, pinned host, GPU, disk) against what
  the machine has free, and what to change when memory is short. For a remote dataset it suggests a local cache
  (`forebay.tuning.IO(cache_mb=)`); turning it on is the user's choice.
- Look up exact signatures with `help(forebay.Image)`, `help(forebay.Clips)` and friends: the docstrings are the API reference.

### What forebay does not do

A stream of unknown length with no index, a sampler that changes within an epoch from training state (between
epochs it works: see "Sampling steered by training" in the docs), formats no source decodes (they still work
through `forebay.Bytes` or `forebay.Python`), and a few augmentations (AutoAugment, TrivialAugment, AugMix, elastic). Say so rather than
forcing a port.

## Working on forebay

### Layout

| Path | Contents |
|---|---|
| `python/forebay/` | the Python package (API, planner front end, priming, explain, tuning) |
| `python/src/` | the PyO3 extension module `forebay._forebay` (its types: `python/forebay/_forebay.pyi`) |
| `python/tests/` | the Python suite; GPU tests run with `FOREBAY_GPU_TESTS=1` |
| `crates/` | the Rust engine: `forebay-core`, `-plan`, `-io`, `-manifest`, `-index`, `-runtime` (the services engines reuse: row planning and reads, window reads, batch delivery on the device or host with the batch's dataset fields, the decoded pool, the cache of remote reads, the dataset handle, the engine of a CPU decoder (`ItemEngine<D>`), the debug switches), `-image` (the image engine and the `image_tiles` decoder), `-video` (the video engine), `-tensor` (the tensor engine and the `npy` decoder), `-tokens` (the token engine), `-audio` (the audio engine), `-boxes` (the box engine: boxes of volumes and windows of Zarr stores, cut from their chunks), `-pipeline` (the join of several engines over one plan, built on `forebay-source` alone: no engine depends on it; formats depend on neither it nor each other), `-gpu` (device and pinned memory, the NVIDIA decoder wrappers, the Triton kernel launcher, DLPack, NVTX: no plans, indexes or manifests), `-augment` (the built-in augment stages on the CPU and their GPU executors: no format depends on it, nor it on a format or the pipeline), `-codec` (every codec: FBZC, image, audio, JPEG packs, libavcodec decoding behind the `libav` feature), `-encode`, `-columns`; `forebay-source` (the neutral source interface: engines, feeds, joins, failed examples and the CPU decoder extension point) and `forebay-pointcloud` (a decoder built on it) |
| `docs/` | the MkDocs site; `docs/snippets/*.py` are the code examples, run by the test suite |
| `zoo/` | canonical loaders from other projects next to their forebay versions, each with a parity check and a benchmark |
| `bench/` | benchmarks and experiments (`bench/train/multigpu.py`, `bench/modal/` for cloud GPU runs) |
| `plugins/forebay/` | the Claude Code plugin (skills); `.claude-plugin/marketplace.json` at the root lists it |
| `ci/release/` | release scripts; `build-deps.sh` builds the native libraries the wheels bundle (FFmpeg, dav1d, libjpeg-turbo) |

### Build and test

```sh
cargo test                                    # the default crates; needs no CUDA or FFmpeg
pip install -e ./python                       # builds the extension with maturin (needs CUDA, FFmpeg dev libraries)
FOREBAY_GPU_TESTS=1 pytest -n 6 python/tests  # the full suite, GPU tests and the docs snippets included
```

[Building from source](https://forebay.readthedocs.io/en/latest/development/building/) lists the system
dependencies. The full suite takes about 3 minutes with `-n 6` (pytest-xdist: six worker processes, the GPU
tests sharing one GPU) and 11 minutes in one process, on a Ryzen 5 3600 with an RTX 2060 SUPER. It passes in random
order (`pytest -p randomly`) and spread over workers; keep it that way, since tests that depend on each other hide
bugs.

### Before pushing: what CI checks

Run what CI runs; a red `main` blocks everyone.

| CI job | Commands |
|---|---|
| rust | `cargo fmt --all --check`; `python3 ci/crate_deps.py` (the crate dependency rules); `cargo clippy --all-targets -- -D warnings`; `cargo test` |
| engine | `cargo clippy -p forebay-codec -p forebay-gpu -p forebay-runtime -p forebay-tensor -p forebay-tokens -p forebay-audio -p forebay-boxes -p forebay-image -p forebay-video -p forebay-encode -p forebay-python --all-targets -- -D warnings`; `cargo test` of those crates; `mypy.stubtest forebay._forebay` |
| python | `cd python && mypy` (strict); `cd python && ty check` (both configured in `python/pyproject.toml`) |
| docs | `cd python && ruff check --select D forebay`; `cd python && ruff format --check forebay tests && ruff check --select E501 forebay tests` (100 columns); `ruff format --check docs/snippets zoo && ruff check docs/snippets zoo`; `python plugins/forebay/build_references.py --check`; `mkdocs build --strict` |
| python-versions | the engine job's abi3 wheel and the Python suite on CPython 3.13 and 3.14 |
| engine-cpu | the engine crates' and forebay-io's tests on macOS and Windows |
| free-threaded | the extension built for CPython 3.14t and 3.15t, the Python suite with the GIL off |

CI has no GPU, so the GPU tests run on a machine that has one. `tools/gpu_check.py` checks out a pull request's
head commit, builds it, runs the suite with `FOREBAY_GPU_TESTS=1` and writes a report signed with your SSH key:
`--comment` posts it on the pull request (the `gpu-report` workflow turns it into the `gpu (self-reported)`
status), and maintainers set the `gpu` status with `--status`. [Building from
source](https://forebay.readthedocs.io/en/latest/development/building/#gpu-tests-on-a-pull-request) has the details.

The engine jobs build against `ci/release/build-deps.sh`; changing that script rebuilds the bundled libraries
in CI. After pushing, check the run (`gh run list --branch main`), and fix a red run first.

### Commits and changes

- Commits on `main` must be signed; the branch ruleset rejects unsigned commits and non-linear history. A pull
  request whose commits are unsigned cannot be merged as is: squash it into one signed commit.
- Every user-visible change gets a line in `CHANGELOG.md` under `[Unreleased]` (Added, Changed, Removed, Fixed),
  written for someone upgrading.
- Releases follow [Releasing](https://forebay.readthedocs.io/en/latest/development/release/): a release
  candidate first, `ci/release/bump.py` to set the version everywhere (the plugin's version too).

### Design rules

These are decisions, not suggestions; a change that breaks one needs the maintainer's agreement first.

- **Explicit APIs.** Library code never reads environment variables for its own settings (debug switches, tool
  paths, test hooks); those are arguments. Environment variables belong to scripts.
- **No magic strings.** Options are enums or structured specs (`forebay.Jpeg.GPU`, `forebay.Runs(64)`), and an
  option changed in one place is changed everywhere at once: one pattern per concept, no half-migrations.
- **Machine-dependent knobs live in `forebay.Tuning`**, chosen at run time and measured by `forebay.tune`, never
  compiled-in constants.
- **Logging stays out of the way.** Rust code logs with `log::` macros (`forebay_core::logger` writes them), Python with
  `forebay.log._emit`; nothing prints. Info is once per run, per step or sample is debug, and an event that can repeat goes
  through a `Throttle`.
- **Built-in stages are native.** Decode, augmentation, mixup, mosaic and text run in Rust, CUDA or Triton with no
  per-batch Python; `.map` and `.python` are the escape hatches for user code.
- **Rust does the work, Python is the front end.** Major functionality lives in the Rust crates; Python declares, checks and
  wraps. The path of a batch never goes from Rust to Python and back to Rust: an engine finishes its batch before Python
  sees it. User code (`.map`, `forebay.Python`, a custom sampler) is the only exception.
- **User-facing code says `import forebay` and `forebay.X`**, never an alias. Data-in tools are `forebay.index.*`, which leave the
  data where it is and write a manifest, and `forebay.ingest.*`, which write a new dataset.

### Documentation

- Write whole sentences in plain words, one idea per sentence, leading with what the reader needs. No marketing,
  no "we", no "simply" or "just".
- Docs describe the library as it is: no history ("now", "used to", "was fixed"), no bug stories or workarounds.
- Code examples live in `docs/snippets/*.py` and are included with `--8<--`; the test suite runs every one, so an
  example in the docs is a tested example. Keep printed outputs in the page in step with the snippet.
- Every number names its machine. Keep every link and heading anchor working (`mkdocs build --strict`).
- The plugin's skills quote `docs/guides/migrate-pytorch.md`, `docs/concepts/performance.md`,
  `docs/guides/trainers.md` and `docs/examples/train.md`, with the snippets those two include (`trainer_*.py`,
  `train_loop.py`). After editing any of them, run `python plugins/forebay/build_references.py`; CI fails while the
  skills are stale.

### Benchmarks

Numbers that reach the docs are measured, on a named machine, by a script in the repository (`zoo/*/bench.py`,
`bench/`). Measure on an idle machine with warm data, time-boxed (at least 10 batches and 20 seconds after a
warm-up), with repeats back to back; the optimize-loader skill's
[benchmarking.md](plugins/forebay/skills/optimize-loader/reference/benchmarking.md) lists the traps each rule
prevents. The benchmark datasets, and how to rebuild each from its source, are in
[bench/datasets/README.md](bench/datasets/README.md); a cold-read measurement runs under `bench/cold.py`. A zoo entry has `reference.py` (the canonical loader), `forebay_loader.py`, `check.py` (equivalence:
exact where both are deterministic, distributions at stated tolerances otherwise) and `bench.py`.
