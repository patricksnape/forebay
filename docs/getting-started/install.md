# Install

--8<-- "snippets/install_selector.html"

There is one wheel per platform, and NumPy is its only mandatory dependency:

| platform | what runs |
|---|---|
| Linux x86_64 (glibc 2.28+: Ubuntu 20.04, RHEL 8 and newer) | everything: GPU decode and augmentation, and every CPU path |
| Linux aarch64 (glibc 2.28+: Grace Hopper, Grace Blackwell, Arm servers with NVIDIA GPUs) | everything: GPU decode and augmentation, and every CPU path |
| Windows x86_64 | everything: GPU decode and augmentation, and every CPU path |
| macOS arm64 | every CPU path (no NVIDIA driver on macOS) |

forebay loads CUDA lazily: the first time a pipeline uses a GPU, it loads the NVIDIA driver (for CUDA 12 or
13; no CUDA toolkit needed). Where there is no driver, the same wheel runs every lane on pure Rust CPU paths
that work anywhere, at CPU speed ([Without a GPU](outputs.md#without-a-gpu)). There are no separate CUDA 12,
CUDA 13 or CPU-only builds to choose between.

## GPU requirements

- An NVIDIA GPU of compute capability 7.5 or newer (Turing: T4, RTX 20xx, and later). The built-in kernels
  ship as compute 7.5 PTX, which the driver compiles for newer GPUs on first use and caches.
- An NVIDIA driver for CUDA 12 or 13.
- Video decode uses the GPU's NVDEC engine, part of the driver: nothing to install.
- GPU JPEG decode (`forebay.Jpeg.GPU`, `forebay.Jpeg.HARDWARE`) and GPU decompression (`forebay.Decompress.GPU`) use
  NVIDIA's nvJPEG and nvCOMP: the `cu12` / `cu13` extra in the command above installs them for your driver.
  If you also install PyTorch or JAX built for CUDA, their NVIDIA wheels provide the same libraries.
- Re-encoding video on the GPU (`forebay.Video(encoder=forebay.Encoder.NVENC)` when [baking](../concepts/bake.md))
  needs a GPU with the NVENC encoder: GeForce and RTX cards, T4, A10, A40, L4, L40. The A100 and H100 have
  no NVENC; there, re-encode with x264 (the default).

## Check the install

```python
import forebay

forebay.gpu_available()          # True: an NVIDIA driver and a GPU of compute 7.5 or newer
print(forebay.capabilities())    # the driver, each GPU and the decode paths that work on it
```

```text
forebay 0.0.1, 12 CPU cores
NVIDIA driver: yes
GPU 0: NVIDIA GeForce RTX 2060 SUPER, compute 7.5, 8.2 GB
  jpeg: CPU, GPU | decompress: CPU, GPU | video: CPU, NVDEC, HYBRID
optional: torch yes, jax no, pyarrow yes, triton yes, ffmpeg yes
```

[`forebay.capabilities()`][forebay.capabilities.capabilities] returns the same as data: each
[`Gpu`][forebay.capabilities.Gpu] lists the `forebay.Jpeg`, `forebay.Decompress` and `forebay.VideoDecode` options
usable on it, and `problems` says what is missing and how to install it. `python -m forebay` prints the
report; include it in bug reports.

## Optional dependencies

forebay imports these only where they are used. Install the Python packages with pip when you need them
(`pip install torch`); `ffmpeg` is a program, below.

| package | for |
|---|---|
| `torch` | [`Pipeline.to_torch`][forebay.Pipeline.to_torch] |
| `jax` | [`Pipeline.to_jax`][forebay.Pipeline.to_jax] |
| `pyarrow` | reading `.parquet` tables (`index_table(rows=...)`, `annotate(...).from_table(...)`); passing pyarrow tables in. Indexing, annotations and attributes do not need it |
| `triton` | compiling your own kernels ([`Pipeline.kernel`][forebay.Pipeline.kernel]); the built-in ones ship precompiled |
| `ffmpeg` (the program) | x264 re-encodes when [baking](../concepts/bake.md) or ingesting, and `--transcode-audio` |

forebay bundles its own FFmpeg libraries for decoding and NVENC. The `ffmpeg` program is needed only for
libx264, which is GPL and so is never part of forebay: forebay runs it as a separate program. Install it from
your system's package manager (`apt install ffmpeg`, `brew install ffmpeg`, `winget install ffmpeg`) or use
any static build. forebay runs the `ffmpeg` on your `PATH`, or the one you name with `forebay.Video(ffmpeg=)` /
`ingest_lance --ffmpeg`.

## Docker

The container needs the NVIDIA Container Toolkit on the host, and **the `video` driver capability** for NVDEC:
the toolkit mounts only the compute libraries by default, and without `libnvcuvid` the video lanes cannot use
the GPU (`forebay.capabilities()` then reports NVDEC missing). No CUDA base image is needed, because the driver comes
from the host:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir "forebay[cu12]" torch
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
```

```sh
docker run --gpus all my-image python -m forebay
```

## Building from source

To build the wheel yourself, on any platform or in the release workflow's own container, see
[Building from source](../development/building.md).
