# Building from source

The release workflow builds the published wheels ([Releasing](release.md)). You can build the same wheel
yourself in its container, or build on your own machine with the dependencies below.

## In the release container (Linux, Docker only)

[cibuildwheel](https://cibuildwheel.pypa.io) builds the Linux wheels in its pinned `manylinux_2_28`
image, from the `[tool.cibuildwheel]` configuration in `python/pyproject.toml`. The same command builds the
same wheel on any machine with Docker. It builds the native dependencies from source, compiles and embeds
the Triton kernels, and bundles and audits the libraries. It then checks the result and tests it in a clean
environment.

```sh
git clone https://github.com/patricksnape/forebay
cd forebay
pipx run cibuildwheel --platform linux --archs x86_64 --output-dir dist python    # aarch64 on an arm64 host
pip install dist/forebay-*.whl
```

The first build takes about an hour. It builds FFmpeg, dav1d, Lance and the Rust crates from source, and
optimises the extension for size.

## On your machine

Every platform needs these tools.

| tool | why |
|---|---|
| Python 3.12 or newer | the package |
| Rust, stable ([rustup](https://rustup.rs)) | the extension |
| `protoc` | Lance's build compiles protobuf schemas |
| FFmpeg 9 (libavcodec, libavutil, libavformat, libswscale) and libjpeg-turbo 3, with their development files | decode and NVENC |

`ci/release/build-deps.sh PREFIX` builds the same FFmpeg, dav1d and libjpeg-turbo as the published wheels
into `PREFIX`. A distribution's FFmpeg works too, but it is often GPL because it includes x264 and x265. The
wheels bundle an LGPL FFmpeg that contains only NVENC and the decoders Forebay uses.

Two parts are optional. With the CUDA toolkit's NVTX headers, the build compiles in Forebay's NVTX ranges.
With `FOREBAY_TRITON_BASELINE` set, the build embeds precompiled kernels. Without it, the built-in kernels
compile on first use and need `triton`. Nothing else needs the CUDA toolkit.

`.cargo/config.toml` starts every function on a 64-byte boundary, so a benchmark of two builds compares their
code and not where the linker placed it. A `RUSTFLAGS` environment variable replaces those flags: add
`-C llvm-args=-align-all-functions=6` to it when you set one.

=== "Linux"

    | dependency | Debian / Ubuntu |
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

    | dependency | Homebrew |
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

    | dependency | where from |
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

CI has no GPU, so the GPU tests run on a contributor's machine. `tools/gpu_check.py` checks out a pull
request's head commit in its own worktree, builds it into a Python environment, runs the suite with
`FOREBAY_GPU_TESTS=1`, and writes a report. The report records the commit, the counts, the failed and
skipped tests, the GPU, the driver and the NVIDIA wheels. It is signed with your SSH key.

```sh
python tools/gpu_check.py --pr 123 --python ~/envs/forebay/bin/python --memory 28G --comment
```

The environment needs maturin, the test dependencies and the build's system dependencies listed above.
`--memory` runs the suite in its own `systemd-run --user` unit with that memory cap, on Linux.
`--comment` posts the report on the pull request through the `gh` CLI.

The `gpu-report` workflow checks every report comment and sets the commit status
`gpu (self-reported)` on the commit. The report has to be signed by one of the commenter's SSH keys on
GitHub, either a signing key or an authentication key, and it has to be for the pull request's head commit.
A new push therefore needs a new report. The status shows who ran the suite and on which GPU. It does not
prove that the suite ran, so maintainers run the same tool with `--status`, which sets the `gpu` status
directly and needs write access.
