# Install

Forebay requires **CPython 3.12 or later**. To install from this checkout, follow the
[platform build instructions](../development/building.md#on-your-machine). On Linux you can also
[build a wheel in Docker](../development/building.md#in-the-release-container-linux-docker-only).

If you already have a wheel, put it in a directory named `dist` and run the command below from its
parent directory. Choose the CUDA version supported by your driver, or **None** for CPU use.
NumPy is the only required Python dependency of the base package.

--8<-- "snippets/install_selector.html"

| platform | what runs |
|---|---|
| Linux x86_64 (glibc 2.28+: Ubuntu 20.04, RHEL 8 and newer) | everything: GPU decode and augmentation, and every CPU path |
| Linux aarch64 (glibc 2.28+: Grace Hopper, Grace Blackwell, Arm servers with NVIDIA GPUs) | everything: GPU decode and augmentation, and every CPU path |
| Windows x86_64 | everything: GPU decode and augmentation, and every CPU path |
| macOS arm64 | every CPU path, since macOS has no NVIDIA driver |

forebay loads CUDA lazily. The first time a pipeline uses a GPU, it loads the NVIDIA driver for CUDA 12
or 13, and no CUDA toolkit is needed. Where there is no driver, the same wheel runs every lane on pure Rust
CPU paths that work anywhere, at CPU speed ([Without a GPU](outputs.md#without-a-gpu)). There are no
separate CUDA 12, CUDA 13 or CPU-only builds to choose between.

## GPU requirements

- An NVIDIA GPU of compute capability 7.5 or newer, which means Turing (T4, RTX 20xx) and later. The
  built-in kernels ship as compute 7.5 PTX. The driver compiles them for newer GPUs on first use and caches
  the result.
- An NVIDIA driver for CUDA 12 or 13.
- Video decode uses the GPU's NVDEC engine. It is part of the driver, so there is nothing to install.
- GPU JPEG decode (`forebay.Jpeg.GPU` and `forebay.Jpeg.HARDWARE`) and GPU decompression
  (`forebay.Decompress.GPU`) use NVIDIA's nvJPEG and nvCOMP. The `cu12` or `cu13` extra in the command
  above installs them for your driver. PyTorch or JAX built for CUDA also bring the same libraries in their
  NVIDIA wheels.
- Re-encoding video on the GPU when [priming](../concepts/priming.md) needs a GPU with the NVENC encoder. You
  choose it with `forebay.Video(encoder=forebay.Encoder.NVENC)`. GeForce and RTX cards, T4, A10, A40, L4
  and L40 have NVENC. The A100 and H100 do not, so on those re-encode with x264, which is the default.

## Check the install

```python
import forebay

forebay.gpu_available()          # True: an NVIDIA driver and a GPU of compute 7.5 or newer
print(forebay.capabilities())    # the driver, each GPU and the decode paths that work on it
```

```text
forebay 0.1.0rc2, 12 CPU cores
NVIDIA driver: yes
GPU 0: NVIDIA GeForce RTX 2060 SUPER, compute 7.5, 8.2 GB
  jpeg: CPU, GPU | decompress: CPU, GPU | video: CPU, NVDEC, HYBRID
optional: torch yes, jax no, pyarrow yes, triton yes, ffmpeg yes
```

[`forebay.capabilities()`][forebay.capabilities.capabilities] returns the same information as data. Each
[`Gpu`][forebay.capabilities.Gpu] lists the `forebay.Jpeg`, `forebay.Decompress` and `forebay.VideoDecode`
options that work on it, and `problems` says what is missing and how to install it. `python -m forebay`
prints the report. Include it in bug reports.

## Optional dependencies

forebay imports these only where they are used. Install the Python packages with pip when you need them,
for example `pip install torch`. `ffmpeg` is a program, and the section below covers it.

| package | for |
|---|---|
| `forebay[lance]` | indexing an existing Lance dataset with pylance and PyArrow |
| `torch` | [`Pipeline.to_torch`][forebay.Pipeline.to_torch] |
| `jax` | [`Pipeline.to_jax`][forebay.Pipeline.to_jax] |
| `pyarrow` | reading `.parquet` tables with `index_table(rows=...)` or `annotate(...).from_table(...)`, and passing pyarrow tables in. Indexing, annotations and attributes do not need it. |
| `triton` | compiling your own kernels with [`Pipeline.kernel`][forebay.Pipeline.kernel]. The built-in kernels ship precompiled. |
| `ffmpeg` (the program) | x264 re-encodes when [priming](../concepts/priming.md) or ingesting, and `--transcode-audio` |

forebay bundles its own FFmpeg libraries for decoding and NVENC. The `ffmpeg` program is needed only for
libx264. libx264 is GPL, so it is never part of forebay, and forebay runs it as a separate program. Install
`ffmpeg` from your system's package manager (`apt install ffmpeg`, `brew install ffmpeg` or `winget install
ffmpeg`), or use any static build. forebay runs the `ffmpeg` on your `PATH`. To use another one, name it
with `forebay.Video(ffmpeg=)` or `ingest_video --ffmpeg`.

## Docker

The container needs the NVIDIA Container Toolkit on the host, and it needs **the `video` driver
capability** for NVDEC. By default the toolkit mounts only the compute libraries. Without `libnvcuvid` the
video lanes cannot use the GPU, and `forebay.capabilities()` reports NVDEC as missing. No CUDA base image is
needed, because the driver comes from the host.

```dockerfile
FROM python:3.12-slim
COPY dist/ /wheels/
RUN python -m pip install --no-cache-dir --find-links=/wheels "forebay[cu12]" torch
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
```

```sh
docker run --gpus all my-image python -m forebay
```

## Building from source

[Building from source](../development/building.md) shows how to build the wheel yourself, on any platform
or in the release workflow's own container.
