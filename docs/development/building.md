# Building from source

You need a build from source to change Forebay's Rust code, or to run it on a platform
without a wheel. There are two ways to make one.

| Build | What you need | What you get |
|---|---|---|
| [In the release container](#in-the-release-container-linux-docker-only) | Linux and Docker | The same wheel as the published one |
| [On your machine](#on-your-machine) | A Rust toolchain and the libraries below | An installed package, on Linux, macOS or Windows |

To publish a release, see [Releasing](release.md).

## In the release container (Linux, Docker only)

[cibuildwheel](https://cibuildwheel.pypa.io) builds the published Linux wheels in its
pinned `manylinux_2_28` image, from the `[tool.cibuildwheel]` configuration in
`python/pyproject.toml`. The same command builds the same wheel on any machine with
Docker.

```sh
git clone https://github.com/patricksnape/forebay
cd forebay
pipx run cibuildwheel --platform linux --archs x86_64 --output-dir dist python    # aarch64 on an arm64 host
pip install dist/forebay-*.whl
```

The build takes these steps.

1. Build the native dependencies from source.
2. Compile the Triton kernels and embed them.
3. Bundle the libraries and audit them.
4. Check the result and test it in a clean environment.

The first build takes about an hour. It builds FFmpeg, dav1d, Lance and the Rust crates
from source, and optimises the extension for size.

## On your machine

Every platform needs these tools.

| Tool | Why |
|---|---|
| Python 3.12 or newer | The package |
| Rust, stable ([rustup](https://rustup.rs)) | The extension |
| `protoc` | Lance's build compiles protobuf schemas |
| FFmpeg 9 (libavcodec, libavutil, libavformat, libswscale) and libjpeg-turbo 3, with their development files | Decoding and NVENC |

### FFmpeg and libjpeg-turbo

`ci/release/build-deps.sh PREFIX` builds the same FFmpeg, dav1d and libjpeg-turbo as the
published wheels into `PREFIX`.

A distribution's FFmpeg works too, but it is often GPL because it includes x264 and x265.
The wheels bundle an LGPL FFmpeg that contains only NVENC and the decoders Forebay uses.

### Optional parts

- **NVTX ranges.** If the NVTX headers of the CUDA toolkit are present, the build compiles
  in Forebay's NVTX ranges.
- **Precompiled kernels.** If `FOREBAY_TRITON_BASELINE` is set, the build embeds
  precompiled kernels. Without it, the built-in kernels compile on first use and need
  `triton`.

Nothing else needs the CUDA toolkit.

### `RUSTFLAGS`

`.cargo/config.toml` starts every function on a 64-byte boundary. A benchmark of two
builds then compares their code and not where the linker placed it. A `RUSTFLAGS`
environment variable replaces those flags, so add `-C llvm-args=-align-all-functions=6` to
it when you set one.

### Build and install

=== "Linux"

    | Dependency | Debian / Ubuntu |
    |---|---|
    | build tools | `apt install build-essential pkg-config clang libclang-dev cmake ninja-build nasm meson` |
    | `protoc` | `apt install protobuf-compiler` |
    | FFmpeg, libjpeg-turbo | `ci/release/build-deps.sh ~/forebay-deps` |

    ```sh
    git clone https://github.com/patricksnape/forebay
    cd forebay
    ci/release/build-deps.sh ~/forebay-deps
    export PKG_CONFIG_PATH=~/forebay-deps/lib/pkgconfig LD_LIBRARY_PATH=~/forebay-deps/lib
    pip install ./python
    ```

=== "macOS"

    | Dependency | Homebrew |
    |---|---|
    | build tools | `brew install pkgconf cmake ninja nasm meson` |
    | `protoc` | `brew install protobuf` |
    | FFmpeg, libjpeg-turbo | `ci/release/build-deps.sh ~/forebay-deps`, without NVENC on macOS |

    ```sh
    git clone https://github.com/patricksnape/forebay
    cd forebay
    ci/release/build-deps.sh ~/forebay-deps
    export PKG_CONFIG_PATH=~/forebay-deps/lib/pkgconfig DYLD_LIBRARY_PATH=~/forebay-deps/lib
    pip install ./python
    ```

=== "Windows"

    | Dependency | Where from |
    |---|---|
    | compiler | Visual Studio Build Tools (MSVC, the Windows SDK) |
    | Rust | `rustup`, the MSVC toolchain |
    | build tools | CMake, Ninja, NASM and LLVM (for bindgen's libclang), each with `winget install` |
    | `protoc` | `winget install Google.Protobuf` |
    | FFmpeg's build environment | [MSYS2](https://www.msys2.org), then `pacman -S make diffutils pkgconf` |
    | FFmpeg, libjpeg-turbo | `ci\release\build-deps-windows.ps1 C:\forebay-deps` |

    In PowerShell:

    ```powershell
    git clone https://github.com/patricksnape/forebay
    cd forebay
    powershell -ExecutionPolicy Bypass -File ci\release\build-deps-windows.ps1 C:\forebay-deps
    $env:FFMPEG_DIR = "C:\forebay-deps"
    $env:TURBOJPEG_SOURCE = "explicit"; $env:TURBOJPEG_DYNAMIC = "1"
    $env:TURBOJPEG_LIB_DIR = "C:\forebay-deps\lib"; $env:TURBOJPEG_INCLUDE_DIR = "C:\forebay-deps\include"
    $env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
    pip install delvewheel
    pip wheel ./python --no-deps -w raw
    delvewheel repair --add-path C:\forebay-deps\bin -w dist (Get-ChildItem raw\*.whl)
    pip install (Get-ChildItem dist\*.whl)
    ```

    `delvewheel` copies the dependencies' DLLs into the wheel, because Python does not search `PATH` for
    an extension's DLLs. If `protoc` came from WinGet, set `$env:PROTOC` to the `protoc.exe` in its package
    directory. The `include` directory of well-known types sits next to that file, not next to WinGet's
    link.

## Tests

```sh
cargo test                                           # the Rust crates
pip install pytest pytest-xdist && pytest -n 6 python/tests  # the Python suite (GPU tests skip)
FOREBAY_GPU_TESTS=1 pytest -n 6 python/tests                # with the GPU tests (an NVIDIA GPU, ffmpeg)
```

## GPU tests on a pull request

CI has no GPU, so the GPU tests run on a contributor's machine. `tools/gpu_check.py` does
this for the head commit of a pull request.

1. It checks out the commit in a worktree of its own.
2. It builds the commit into a Python environment.
3. It runs the suite with `FOREBAY_GPU_TESTS=1`.
4. It writes a report, signed with your SSH key. The report records the commit, the
   counts, the failed and skipped tests, the GPU, the driver and the NVIDIA wheels.

```sh
python tools/gpu_check.py --pr 123 --python ~/envs/forebay/bin/python --memory 28G --comment
```

The environment needs maturin, the test dependencies and the system dependencies listed
above.

| Option | What it does |
|---|---|
| `--memory` | On Linux, runs the suite in its own `systemd-run --user` unit with that memory cap. |
| `--comment` | Posts the report on the pull request through the `gh` CLI. |
| `--status` | Sets the `gpu` status on the commit directly. This needs write access. |

### What the report proves

The `gpu-report` workflow checks every report comment and sets the commit status
`gpu (self-reported)`. It accepts a report under two conditions.

- The report is signed by one of the commenter's SSH keys on GitHub, either a signing key
  or an authentication key.
- The report is for the head commit of the pull request. A new push therefore needs a new
  report.

The status shows who ran the suite and on which GPU. It does not prove that the suite ran.
For that reason, maintainers run the same tool with `--status`.
