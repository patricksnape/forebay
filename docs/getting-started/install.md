# Install

Install forebay from PyPI with **CPython 3.12 or later**. Choose your platform and the CUDA version
supported by your NVIDIA driver, or **None** for CPU use. The command includes `--pre` to select
a release candidate. Omit `--pre` when installing a final release. The base package requires only NumPy.

--8<-- "snippets/install_selector.html"

| platform | what runs |
|---|---|
| Linux x86_64 (glibc 2.28+: Ubuntu 20.04, RHEL 8 and newer) | everything: GPU decode and augmentation, and every CPU path |
| Linux aarch64 (glibc 2.28+: Grace Hopper, Grace Blackwell, Arm servers with NVIDIA GPUs) | everything: GPU decode and augmentation, and every CPU path |
| Windows x86_64 | everything: GPU decode and augmentation, and every CPU path |
| macOS arm64 | every CPU path, since macOS has no NVIDIA driver |

forebay loads CUDA lazily. The first time a pipeline uses a GPU, it loads the NVIDIA driver for CUDA 12
or 13, and no CUDA toolkit is needed. Where there is no driver, the same wheel runs every source and stage on pure Rust
CPU paths that work anywhere, at CPU speed ([Without a GPU](outputs.md#without-a-gpu)). There are no
separate CUDA 12, CUDA 13 or CPU-only builds to choose between.

Free-threaded CPython (3.14t, 3.15t) has its own wheels, and forebay keeps the GIL off. Per-sample Python in
[`forebay.Python`][forebay.Python] then runs on all of its threads at once instead of one at a time:
a pure-Python function ran 5.6x faster and a small-array NumPy function 3x faster at 12 threads than at their
best with the GIL (RTX 2060 SUPER machine, 12 logical cores). The built-in stages run at the same speed either
way, because they never hold the GIL.

## GPU requirements

- An NVIDIA GPU of compute capability 7.5 or newer, which means Turing (T4, RTX 20xx) and later. The
  built-in kernels ship as compute 7.5 PTX. The driver compiles them for newer GPUs on first use and caches
  the result.
- An NVIDIA driver for CUDA 12 or 13.
- Video decode uses the GPU's NVDEC engine. It is part of the driver, so there is nothing to install.
- GPU JPEG decode (`forebay.Jpeg.GPU` and `forebay.Jpeg.HARDWARE`), GPU JPEG 2000 and TIFF decode
  (`forebay.Jpeg2000.GPU`, `forebay.Tiff.GPU`) and GPU decompression (`forebay.Decompress.GPU`) use NVIDIA's
  nvJPEG, nvJPEG2000, nvTIFF and nvCOMP. The `cu12` or `cu13` extra in the command above installs them for
  your driver. PyTorch or JAX built for CUDA also bring nvJPEG in their NVIDIA wheels.
- Encoding video on the GPU, when [priming](../concepts/priming.md) or when a `forebay.writer.Writer` writes frame
  arrays, needs a GPU with the NVENC encoder. You choose it with
  `forebay.writer.Video(encoder=forebay.options.Encoder.NVENC)`. GeForce and RTX cards, T4, A10, A40, L4 and L40 have
  NVENC. The A100 and H100 do not, so on those encode with x264, which is the default.

## Check the install

```python
import forebay

# True: an NVIDIA driver and a GPU of compute 7.5 or newer
forebay.gpu_available()
# the driver, each GPU and the decode paths that work on it
print(forebay.capabilities())
```

```text
forebay 0.1.0rc3, 12 CPU cores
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
| `pyarrow` | reading `.parquet` tables with `forebay.index.table(rows_path=...)` or `annotate(...).from_table(...)`, and passing pyarrow tables in. Indexing, annotations and attributes do not need it. |
| `triton` | compiling your own kernels with [`Pipeline.kernel`][forebay.Pipeline.kernel]. The built-in kernels ship precompiled. |
| `ffmpeg` (the program) | x264 re-encodes when [priming](../concepts/priming.md) or ingesting, and `--transcode-audio` |

forebay uses its bundled FFmpeg libraries to decode video. Builds after 0.1.0rc3 also use them to
index video. If you use 0.1.0rc3, video indexing needs `ffprobe` on your `PATH`.

For an x264 encode or an audio transcode during ingest, forebay calls the `ffmpeg` program. Install
`ffmpeg` from your system's package manager (`apt install ffmpeg`, `brew install ffmpeg` or `winget install
ffmpeg`), or use a static build. forebay looks for `ffmpeg` on your `PATH`. To use another executable, set its path
with `forebay.writer.Video(ffmpeg=)` or `ingest_video --ffmpeg`.

## Docker

The container needs the NVIDIA Container Toolkit on the host, and it needs **the `video` driver
capability** for NVDEC. By default the toolkit mounts only the compute libraries. Without `libnvcuvid` the
`forebay.Video` sources cannot use the GPU, and `forebay.capabilities()` reports NVDEC as missing. No CUDA base image is
needed, because the driver comes from the host.

```dockerfile
FROM python:3.12-slim
RUN python -m pip install --no-cache-dir --pre "forebay[cu12]"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
```

```sh
docker run --gpus all my-image python -m forebay
```

## Building from source

[Building from source](../development/building.md) shows how to build the wheel yourself, on any platform
or in the release workflow's own container.
