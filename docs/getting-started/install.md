# Install

```sh
pip install forebay
```

NumPy is the only mandatory dependency. What a wheel contains depends on the platform:

| platform | build | what runs |
|---|---|---|
| Linux x86_64, aarch64 (glibc 2.28+: Ubuntu 20.04, RHEL 8 and newer) | CUDA | everything: GPU decode and augmentation, plus all CPU paths |
| macOS arm64 | CPU | planning, the plan view, indexing, the Python lane |

The Linux wheel loads CUDA at run time: it installs on any machine, and uses a GPU when an NVIDIA driver is
present. You need a driver, not the CUDA toolkit.

## GPU requirements

- An NVIDIA GPU of compute capability 7.5 or newer (Turing: T4, RTX 20xx, and later). The built-in kernels
  ship as compute 7.5 PTX, which the driver compiles for newer GPUs on first use and caches.
- An NVIDIA driver for CUDA 12 or 13.
- Video decode uses the GPU's NVDEC engine through the driver (`libnvcuvid`); nothing to install.
- GPU JPEG decode (`fb.Jpeg.NVJPEG`, `fb.Jpeg.HARDWARE`) and GPU decompression (`fb.Decompress.GPU`) use
  NVIDIA's nvJPEG and nvCOMP. Install them with the extra for your CUDA version:

```sh
pip install "forebay[cu12]"     # CUDA 12 driver
pip install "forebay[cu13]"     # CUDA 13 driver
```

If you also install PyTorch or JAX built for CUDA, their NVIDIA wheels provide the same libraries.

## Optional dependencies

forebay imports these only where they are used:

| package | for |
|---|---|
| `torch` | [`Pipeline.to_torch`][forebay.Pipeline.to_torch] |
| `jax` | [`Pipeline.to_jax`][forebay.Pipeline.to_jax] |
| `pyarrow` | indexing data (`forebay.tools.index_files`, `index_table`) and annotations |
| `pylance` | Lance datasets and annotations (`pip install "forebay[annotate]"`) |
| `triton` | compiling your own kernels ([`Pipeline.kernel`][forebay.Pipeline.kernel]); the built-in ones ship precompiled |
| `ml_dtypes` | bfloat16 batches through [`Pipeline.to_numpy`][forebay.Pipeline.to_numpy] |
| `ffmpeg` (the program) | re-encoding video when [baking](../concepts/bake.md) |

## Check the install

```python
import forebay as fb
from forebay import _forebay

print(fb.__version__, "CUDA build" if _forebay.HAS_CUDA else "CPU build")
_forebay.cuda_synchronize(0)        # raises if no driver or no GPU is visible
```

## Build from source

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
forebay uses (H.264, HEVC and AV1 through dav1d), see `ci/release/build-deps.sh`.
