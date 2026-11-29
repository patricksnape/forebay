# Releasing

Releases are cut by pushing a tag. `.github/workflows/release.yml` builds and checks every artefact on every
run; publishing happens only from a tag, and only once it is switched on.

## Versions

The one version is `[workspace.package] version` in the root `Cargo.toml`. The Rust crates inherit it, the
internal `[workspace.dependencies]` pin it, and maturin gives the Python package the same version. A tag is
`v<version>`: `v0.1.0`. Pre-releases use PEP 440 in the tag (`v0.1.0rc1`) and SemVer in `Cargo.toml`
(`0.1.0-rc.1`); they go to TestPyPI only, and the crates are not published. `ci/release/check_version.py`
checks the tag against `Cargo.toml`.

## What a release builds

| job | artefact |
|---|---|
| `sdist` | the source distribution |
| `wheels` | one abi3 wheel per platform, built by [cibuildwheel](https://cibuildwheel.pypa.io) |
| `wheels-windows` | the Windows wheel (after `wheels`: it embeds the Linux x86_64 job's Triton PTX) |
| `pypi` | uploads the wheels and sdist (trusted publishing) |
| `crates` | `cargo publish --workspace` (trusted publishing) |
| `github` | a draft GitHub release with every artefact attached |

| wheel | build | image |
|---|---|---|
| Linux x86_64, aarch64 | CUDA loaded at run time | `manylinux_2_28` (glibc 2.28) |
| Windows x64 | CUDA loaded at run time | `windows-2022`, MSVC |
| macOS arm64 | the same (no NVIDIA driver: the CPU paths) | macOS 11+ |

cibuildwheel reads `[tool.cibuildwheel]` in `python/pyproject.toml`, and runs every Linux build in its pinned
`manylinux_2_28` image (`dependency-versions = "pinned"` fixes the image digest per cibuildwheel release). For
each Linux wheel:

1. `ci/release/before-all-linux.sh` (once per container) builds the native dependencies from source
   (`ci/release/build-deps.sh`: dav1d, an LGPL FFmpeg with only libavcodec / libavutil and the H.264, HEVC and
   dav1d decoders, libjpeg-turbo), copies their licence texts into the package, installs the build-time parts of
   the CUDA toolkit (`nvcc` for version detection, the NVTX and NVRTC headers) and Rust, then builds and
   installs a first forebay to compile the built-in Triton kernels to compute 7.5 PTX (no GPU needed; PTX does
   not depend on the host);
2. maturin builds the CUDA extension with that PTX embedded (`FOREBAY_TRITON_BASELINE`), stripped;
3. `auditwheel repair` bundles the native dependencies into `forebay.libs` and tags the wheel
   `manylinux_2_28`; CUDA's own libraries are never bundled (they are loaded with `dlopen`);
4. `ci/release/check_wheel.py` rejects a wheel that bundles a GPL library or an unexpected one, lacks the
   bundled licences, or exceeds PyPI's 100 MiB limit (and, on a tag, whose version is not the tag's);
5. `ci/release/smoke.py` runs against the wheel installed in a clean environment without torch, JAX or a GPU.

The Windows wheel follows the same steps: `ci/release/before-all-windows.ps1` installs protoc and NASM and runs
`build-deps.sh` in MSYS2 with MSVC (`ci/release/build-deps-windows.ps1`: the same sources and configuration);
the Linux x86_64 job hands over its Triton PTX (`triton-baseline.tar.gz`); `delvewheel repair` bundles the DLLs
into `forebay.libs`.

Every action is pinned to a commit SHA; `dependency-versions = "pinned"` pins cibuildwheel's own tools.

The same build runs locally with Docker and nothing else installed, from a clean checkout:

```sh
pipx run cibuildwheel --platform linux --archs x86_64 --output-dir dist python   # (aarch64 on an arm64 host)
```

## Cutting a release

1. Set the version in `Cargo.toml` (`[workspace.package]` and the `forebay-*` entries of
   `[workspace.dependencies]`), commit.
2. Optionally run the workflow by hand (Actions > release > Run workflow) for a dry run; pull requests that
   touch the release machinery run it too.
3. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`.
4. Check the draft GitHub release, then publish it.

## Switching publishing on

Once, before the first release:

- PyPI and TestPyPI: register a trusted publisher for the project (owner `patricksnape`, repository
  `forebay`, workflow `release.yml`, environments `pypi` and `testpypi`).
- crates.io: publish the first version of each crate by hand (crates.io's trusted publishing is configured
  per existing crate), then add the trusted publisher for workflow `release.yml`, environment `crates-io`.
- GitHub: create the environments `pypi`, `testpypi` and `crates-io` (add required reviewers to gate each
  upload), and set the repository variables `FOREBAY_PUBLISH_PYPI=true` and `FOREBAY_PUBLISH_CRATES=true`.
