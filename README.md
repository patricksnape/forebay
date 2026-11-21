# forebay

Fast, framework-agnostic data loading for GPU training on multimodal data (video, audio, metadata)
stored in remote object stores.

A forebay is the reservoir just upstream of a hydro plant's intake pipes, kept full so the turbines
never starve. That is the job: keep the GPUs fed.

**Status:** pre-alpha. Nothing here is usable yet.

## Design in one paragraph
A deterministic planner decides, ahead of time, which samples every rank reads at every step. A native
(Rust) engine executes that plan: it reads only the byte ranges each sample needs from object storage,
lands them in pinned memory once, decodes video on the GPU (NVDEC) and audio on the CPU, and hands
batches to any framework through DLPack. Every stage is measured against the machine's real limits, so
the bottleneck is reported, not guessed. Pipelines can be recorded and "baked" into a dataset laid out
in exactly the order they read it.

## Layout
| path | contents |
|---|---|
| `crates/forebay-core` | pinned arenas, buffers, stage executor, backpressure, stats |
| `crates/forebay-io` | object-store transports and the read scheduler |
| `crates/forebay-plan` | the deterministic planner |
| `crates/forebay-manifest` | per-sample byte-range manifest format |
| `crates/forebay-index` | ingest-time video/audio packet index |
| `crates/forebay-cuda` | NVDEC decode, GPU transforms, DLPack |
| `crates/forebay-audio` | CPU audio decode and cutting |
| `crates/forebay-lance` | builds manifests from Lance datasets (tool-only) |
| `python/` | Python package (`pip install ./python`) |
| `bench/` | benchmarks and design spikes |

## Development
```sh
cargo test                    # default members: no CUDA, no Lance
cargo build -p forebay-cuda   # needs the CUDA toolkit
pip install -e ./python       # builds the extension with maturin
```

## License
Apache-2.0. See `LICENSE` and `NOTICE`.
