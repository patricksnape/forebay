# Install

You’ll need **CPython 3.12 or later**. Choose your platform below and run the command
in your terminal. For the [first batch tutorial](first-pipeline.md), select **None**
under **GPU driver**. If you want GPU image decoding and decompression, select the
CUDA version your NVIDIA driver supports.

--8<-- "snippets/install_selector.html"

The `--pre` flag lets pip install a release candidate. You can omit it for a final
release. The base package depends only on NumPy.

## Check the install

Run the following in Python to see which devices and decoders Forebay can use.

```python
import forebay

print(forebay.capabilities())
```

Here’s an example from a machine with an NVIDIA GPU.

```text
forebay 0.1.0rc4, 12 CPU cores
NVIDIA driver: yes
GPU 0: NVIDIA GeForce RTX 2060 SUPER, compute 7.5, 8.2 GB
  jpeg: CPU, GPU | decompress: CPU, GPU | video: CPU, NVDEC, HYBRID
optional: torch yes, jax no, pyarrow yes, triton yes, ffmpeg yes
```

If you see `NVIDIA driver: no`, you can still
[read your first batch](first-pipeline.md) on the CPU. If you expected to see a GPU,
check the [troubleshooting guide](../help/faq.md#install).

Use `forebay.gpu_available()` to check whether Forebay can use a GPU.
[`forebay.capabilities()`][forebay.capabilities.capabilities] returns a report
with an entry for each [GPU][forebay.Gpu]. Check its `problems` field for missing
libraries and installation instructions. You can also run `forebay info` in a
terminal. Include the report when filing a bug.

## Supported platforms

| Platform | Architecture | Devices |
|---|---|---|
| Linux (glibc 2.28 or later) | x86_64, aarch64 | CPU, NVIDIA GPU |
| Windows | x86_64 | CPU, NVIDIA GPU |
| macOS | arm64 | CPU |

On Linux and Windows, one wheel supports both CPU and GPU use. Forebay loads
the driver the first time you use a GPU. You can run the
[CPU examples](outputs.md#without-a-gpu) without a driver.

Free-threaded CPython 3.14t and 3.15t have separate wheels. With the GIL disabled,
[`forebay.Python`][forebay.Python] can run your per-sample functions on several
threads at once. The built-in stages already run outside the GIL.

On a workstation with an RTX 2060 SUPER and 12 logical CPU cores, a pure Python
function ran 5.6 times as fast with 12 threads as it did at its best with the
GIL enabled. A NumPy function working on small arrays ran 3 times as fast.

## GPU requirements

You need an NVIDIA driver that supports CUDA 12 or 13 and a GPU with compute capability
7.5 or later, such as a T4 or RTX 20 series card. The driver compiles the built-in
kernels on first use and caches the result. You don’t need the CUDA toolkit.

| Operation | NVIDIA library or hardware |
|---|---|
| Decode JPEG, JPEG 2000 or TIFF images | nvJPEG, nvJPEG2000 or nvTIFF, respectively |
| Decompress data on the GPU | nvCOMP |
| Decode video | NVDEC and the video libraries included with the driver |
| Encode video | NVENC on a supported GPU |

The `cu12` and `cu13` extras install the image libraries and nvCOMP. CUDA builds
of PyTorch and JAX may already provide nvJPEG.

Forebay uses x264 by default when encoding video. To use NVENC when
[priming](../concepts/priming.md) or writing frames, choose
`forebay.writer.Video(encoder=forebay.options.Encoder.NVENC)`. Cards such as the
T4, A10, A40, L4 and L40 support NVENC. On an A100 or H100, use x264.

## Optional dependencies

Install these packages with pip as you need them. For example, run
`python -m pip install torch` to use PyTorch.

| Package | When you need it |
|---|---|
| `torch` | Return PyTorch tensors with [`to_torch`][forebay.Pipeline.to_torch]. |
| `jax` | Return JAX arrays with [`to_jax`][forebay.Pipeline.to_jax]. |
| `forebay[lance]` | Index a Lance dataset using pylance and PyArrow. |
| `pyarrow` | Read Parquet tables with `forebay.index.table` or `annotate(...).from_table(...)`, or pass in PyArrow tables. |
| `triton` | Compile your own kernels with [`Pipeline.kernel`][forebay.Pipeline.kernel]. Forebay ships the built-in kernels precompiled. |

### FFmpeg

Forebay bundles the FFmpeg libraries it needs to index and decode video.
If you use version 0.1.0rc3, video indexing also requires `ffprobe` on your `PATH`.

For x264 encoding or `--transcode-audio`, install the `ffmpeg` program with your
system package manager (`apt install ffmpeg`, `brew install ffmpeg` or
`winget install ffmpeg`). You can also use a static build. Forebay looks for
`ffmpeg` on your `PATH`. To use a different executable, pass its path as `ffmpeg=`
to `forebay.writer.Video` or `forebay.ingest.video`.

## Docker

To use a GPU in Docker, install the NVIDIA Container Toolkit on the host.
For NVDEC, add `video` to `NVIDIA_DRIVER_CAPABILITIES` so the container can load
`libnvcuvid`. You can start with a standard Python image.

```dockerfile
FROM python:3.12-slim
RUN python -m pip install --no-cache-dir --pre "forebay[cu12]"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
```

After building the image as `my-image`, check that Forebay detects the GPU and
lists NVDEC under `video`.

```sh
docker run --gpus all my-image forebay info
```

## Building from source

To build your own wheel locally or in the release container, see
[Building from source](../development/building.md).
