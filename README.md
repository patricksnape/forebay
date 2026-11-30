# forebay

Fast, framework-agnostic data loading for GPU training on multimodal data (video, audio, metadata)
stored in remote object stores.

A forebay is the reservoir just upstream of a hydro plant's intake pipes, kept full so the turbines
never starve. That is the job: keep the GPUs fed.

**Status:** pre-release: the API may still change; build from source (no wheels yet).

**Docs:** guides, examples and the API reference are in `docs/` (MkDocs). Browse them locally:
`pip install mkdocs-material "mkdocstrings[python]" && mkdocs serve`, then open http://127.0.0.1:8000.

## Design in one paragraph
A deterministic planner decides, ahead of time, which samples every rank reads at every step. A native
(Rust) engine executes that plan: it reads only the byte ranges each sample needs from object storage,
lands them in pinned memory once, decodes video on the GPU (NVDEC) and audio on the CPU, and hands
batches to any framework through DLPack. Every stage is measured against the machine's real limits, so
the bottleneck is reported, not guessed. Pipelines can be recorded and "primed" into a dataset laid out
in exactly the order they read it.

Options are enums and small specs, never strings (`forebay.options`, re-exported as `forebay.*`):
`forebay.Plan(ds, shuffle=forebay.Runs(64))`, `.image(crop=forebay.Crop.CENTER, jpeg=forebay.Jpeg.HARDWARE)`. A string raises a
`TypeError` naming the member to pass; `forebay.Crop("center")` parses a wire name (configs, CLIs). Structured
inputs are dataclasses, not dicts or tagged tuples: `.image(clips=forebay.Clips(8, forebay.ClipUnits(first, rows, box)))`,
`Pipeline.explain()` returns a `Report` (`.findings`, `.loader_bound`, `.as_dict()` for JSON).

Where batches go: `.to_torch()`, `.to_jax()`, or with no framework at all (NumPy is the only mandatory
dependency) `.to_dlpack()`, whose batch arrays are forebay's own device tensors. Hand those to any DLPack
consumer (`cupy.from_dlpack(t)`), or as raw pointers to PyCUDA / Numba / C:
`with t.export(stream) as v:` gives `v.ptr`, `v.shape`, `v.strides`, `v.dtype` and
`__cuda_array_interface__`. `stream` waits for the batch; queue your work on it, and the buffer is reused
only after that work. `.to_numpy()` copies each batch to the host (for inspection and CPU consumers).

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
| `crates/forebay-lance` | Lance datasets: manifests, and the bindings behind `forebay.lance` |
| `crates/forebay-columns` | columns between Python and Arrow (no pyarrow) |
| `python/` | Python package (`pip install ./python`) |
| `bench/` | benchmarks and design spikes |

## Development
```sh
cargo test                    # default members: no CUDA, no Lance
pip install -e ./python       # builds the extension with maturin (needs FFmpeg + libjpeg-turbo 3: docs/development/building.md)
FOREBAY_GPU_TESTS=1 cargo test -p forebay-cuda --release          # GPU tests (need ffmpeg with NVENC/NVDEC)
FOREBAY_GPU_TESTS=1 pytest python/tests
```

Benchmarks (`sweep` and `t1_pipeline` need a local S3 endpoint; see `crates/*/examples` headers):
```sh
cargo run --release -p forebay-io --example sweep                 # raw client vs read scheduler
cargo run --release -p forebay-io --features crt --example sweep -- --crt   # zero-copy AWS CRT transport
cargo run --release -p forebay-io --example file_sweep -- <dir> [--cold] [--direct] [--inline]  # local files vs pread
cargo run --release -p forebay-cuda --example tensor_h2d          # page cache -> pinned arena -> GPU
cargo run --release -p forebay-cuda --example tensor_h2d -- --stream --arena-mb 512   # via Scheduler::read_stream
cargo run --release -p forebay-cuda --features crt --example tensor_h2d -- --mode s3 --stream --crt --tensor-par 16  # needs local S3
cargo run --release -p forebay-cuda --example t1_pipeline <manifest dir>   # overlapped IO + NVDEC
```

```python
import torch
import forebay._forebay
dec = forebay._forebay.VideoDecoder(forebay._forebay.Codec.H264, output=forebay._forebay.VideoOutput.RGB_PLANAR,
                                    size=(224, 224))
frames = dec.feed(annexb_bytes) + dec.finish()
x = torch.from_dlpack(frames[0])      # zero-copy uint8 CUDA tensor, shape (3, 224, 224)
```

## License
Apache-2.0. See `LICENSE` and `NOTICE`.
