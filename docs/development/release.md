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
| `linux` | the Linux wheels (x86_64, aarch64), built by `docker/Dockerfile` |
| `macos` | the macOS wheel, built by [cibuildwheel](https://cibuildwheel.pypa.io) |
| `pypi` | uploads the wheels and sdist (trusted publishing) |
| `crates` | `cargo publish --workspace` (trusted publishing) |
| `github` | a draft GitHub release with every artefact attached |

| wheel | build | image |
|---|---|---|
| Linux x86_64, aarch64 | CUDA (CUDA loaded at run time) | `manylinux_2_28` (glibc 2.28) |
| macOS arm64 | CPU | macOS 11+ |

**Linux.** The release builds the wheels with `docker/Dockerfile`, the same file the
[install page](../getting-started/install.md#building-the-wheel-in-a-container) tells users to build with, so the
documented build cannot drift from the published one: a pull request that changes either runs it. In the
`manylinux_2_28` image:

1. `ci/release/before-all-linux.sh` builds the native dependencies from source (`ci/release/build-deps.sh`:
   dav1d, an LGPL FFmpeg with only libavcodec / libavutil and the H.264, HEVC and dav1d decoders,
   libjpeg-turbo), copies their licence texts into the package, installs the build-time parts of the CUDA
   toolkit (`nvcc` for version detection, the NVTX and NVRTC headers) and Rust. It is its own layer, so
   Docker reuses it when only forebay's sources change;
2. a first wheel is built and installed to compile the built-in Triton kernels to compute 7.5 PTX (no GPU
   needed; PTX does not depend on the host);
3. maturin builds the release extension with that PTX embedded (`FOREBAY_TRITON_BASELINE`), stripped;
4. `auditwheel repair` bundles the native dependencies into `forebay.libs` and tags the wheel
   `manylinux_2_28`; CUDA's own libraries are never bundled (they are loaded with `dlopen`);
5. `ci/release/check_wheel.py` rejects a wheel that bundles a GPL library or an unexpected one, lacks the
   bundled licences, or exceeds PyPI's 100 MiB limit (and, on a tag, whose version is not the tag's).

The workflow then installs the wheel in a clean `python:3.12-slim` container, without torch, JAX or a GPU, and
runs `ci/release/smoke.py`. Locally:

```sh
docker build -f docker/Dockerfile --output dist .
```

**macOS.** cibuildwheel reads `[tool.cibuildwheel]` in `python/pyproject.toml`: it builds, repairs
(`delocate`), runs `check_wheel.py` and tests the wheel with `smoke.py` in a clean environment.

Every action is pinned to a commit SHA; `dependency-versions = "pinned"` pins cibuildwheel's own tools.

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
