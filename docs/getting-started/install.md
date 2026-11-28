# Install

```sh
pip install forebay
```

NumPy is the only mandatory dependency. There is one wheel per platform:

| platform | wheel | what runs |
|---|---|---|
| Linux x86_64, aarch64 (glibc 2.28+: Ubuntu 20.04, RHEL 8 and newer) | CUDA | everything: GPU decode and augmentation, and every CPU path |
| Windows x86_64 | CUDA | not available yet (being ported) |
| macOS arm64 | CPU | planning, the plan view, indexing, the Python lane |

The CUDA wheels need no CUDA toolkit. They load the NVIDIA driver when a pipeline first uses a GPU, so the
same wheel works with a CUDA 12 or a CUDA 13 driver, and on a machine without one it runs the CPU paths
([On the CPU](outputs.md#on-the-cpu)). There are no separate CUDA 12, CUDA 13 or CPU-only builds to choose
between.

## GPU requirements

- An NVIDIA GPU of compute capability 7.5 or newer (Turing: T4, RTX 20xx, and later). The built-in kernels
  ship as compute 7.5 PTX, which the driver compiles for newer GPUs on first use and caches.
- An NVIDIA driver for CUDA 12 or 13.
- Video decode uses the GPU's NVDEC engine through the driver (`libnvcuvid`); nothing to install.
- GPU JPEG decode (`fb.Jpeg.GPU`, `fb.Jpeg.HARDWARE`) and GPU decompression (`fb.Decompress.GPU`) use
  NVIDIA's nvJPEG and nvCOMP. Install them with the extra for your driver's CUDA major version:

```sh
pip install "forebay[cu12]"     # CUDA 12 driver
pip install "forebay[cu13]"     # CUDA 13 driver
```

If you also install PyTorch or JAX built for CUDA, their NVIDIA wheels provide the same libraries.

## Check the install

```python
import forebay as fb

fb.gpu_available()          # True: a CUDA build, a driver and a GPU of compute 7.5 or newer
print(fb.capabilities())    # the build, the driver, each GPU and the decode paths that work on it
```

```text
forebay 0.0.1 (CUDA build), 12 CPU cores
NVIDIA driver: yes
GPU 0: NVIDIA GeForce RTX 2060 SUPER, compute 7.5, 8.2 GB
  jpeg: CPU, GPU | decompress: CPU, GPU | video: CPU, NVDEC, HYBRID
optional: torch yes, jax no, pyarrow yes, triton yes, ffmpeg yes
```

[`fb.capabilities()`][forebay.capabilities.capabilities] returns the same as data: each
[`Gpu`][forebay.capabilities.Gpu] lists the `fb.Jpeg`, `fb.Decompress` and `fb.VideoDecode` options
usable on it, and `problems` says what is missing and how to install it. `python -m forebay` prints the
report; include it in bug reports.

## Optional dependencies

forebay imports these only where they are used:

| package | for |
|---|---|
| `torch` | [`Pipeline.to_torch`][forebay.Pipeline.to_torch] |
| `jax` | [`Pipeline.to_jax`][forebay.Pipeline.to_jax] |
| `pyarrow` | indexing data (`forebay.tools.index_files`, `index_table`), attributes and annotations |
| `pylance` | Lance datasets: the Lance ingesters, baking, annotations on a Lance dataset (`pip install "forebay[annotate]"`) |
| `triton` | compiling your own kernels ([`Pipeline.kernel`][forebay.Pipeline.kernel]); the built-in ones ship precompiled |
| `ml_dtypes` | bfloat16 batches through [`Pipeline.to_numpy`][forebay.Pipeline.to_numpy] |
| `ffmpeg` (the program) | re-encoding video when [baking](../concepts/bake.md) |

## Docker

### Running forebay in a container

The container needs the NVIDIA Container Toolkit on the host, and **the `video` driver capability** for NVDEC:
the toolkit mounts only the compute libraries by default, and without `libnvcuvid` the video lanes cannot use
the GPU (`fb.capabilities()` then reports NVDEC missing). No CUDA base image is needed, because the driver comes
from the host:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir "forebay[cu12]" torch
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
```

```sh
docker run --gpus all my-image python -m forebay
```

### Building the wheel in a container

`docker/Dockerfile` in the repository builds the Linux wheel the way the release workflow does, in the same
`manylinux_2_28` image with the same scripts. Those scripts build the native dependencies from source, embed
the compiled Triton kernels, bundle and audit the libraries, and check the result. Use it to build a wheel
that matches a release from any checkout, with nothing installed but Docker:

```sh
git clone https://github.com/patricksnape/forebay
cd forebay
docker build -f docker/Dockerfile --output dist .                            # x86_64
docker build -f docker/Dockerfile --build-arg ARCH=aarch64 --output dist .   # on an arm64 host
pip install dist/forebay-*.whl
```

The first build takes about half an hour (FFmpeg, dav1d and the Rust crates from source); Docker caches the
dependency layer, so later builds of changed sources compile only forebay. The release workflow
(`.github/workflows/release.yml`) builds the published wheels with cibuildwheel from the same
`[tool.cibuildwheel]` configuration in `python/pyproject.toml`: [Releasing](../development/release.md).

## Build from source without Docker

You need Python 3.12 or newer and a Rust toolchain (`rustup`, stable). For the CUDA build you also need the
CUDA toolkit (12.x or 13.x: `nvcc`, the NVTX and NVRTC headers), and the development files of FFmpeg's
libavcodec / libavutil and of libjpeg-turbo 3:

```sh
git clone https://github.com/patricksnape/forebay
cd forebay
MATURIN_PEP517_ARGS="--features cuda" pip install ./python     # CUDA build
pip install ./python                                            # CPU build
```

A source build links the FFmpeg your system provides. Distribution builds of FFmpeg are often GPL (they
include x264 and x265); the published wheels instead bundle an LGPL FFmpeg built with only the decoders
forebay uses (H.264, HEVC and AV1 through dav1d), see `ci/release/build-deps.sh`. A source build without
`FOREBAY_TRITON_BASELINE` compiles the built-in kernels on first use instead (it needs `triton` installed).
