# Releasing

A release is cut by pushing a tag. `.github/workflows/release.yml` builds and checks every artefact on
every run. It publishes only from a tag, and only once publishing is switched on.

## Versions

There is one version, `[workspace.package] version` in the root `Cargo.toml`. The Rust crates inherit
it, the internal `[workspace.dependencies]` pin it, and maturin gives the Python package the same version.
A tag is `v<version>`, for example `v0.1.0`. A pre-release uses PEP 440 in the tag (`v0.1.0rc1`) and
SemVer in `Cargo.toml` (`0.1.0-rc.1`). The tag's channel decides what it publishes:

| Tag | Channel | Publishes |
|---|---|---|
| `v0.1.0` | final | PyPI and crates.io |
| `v0.1.0rc1`, `v0.1.0a1`, `v0.1.0b1` | pre | PyPI and crates.io, so a release candidate is a full release; pip installs it only with `--pre`, and cargo only for a requirement that names the pre-release |
| `v0.1.0.dev0`, `v0.1.0rc1.dev2` | dev | nothing: the workflow builds and checks every artefact |

`ci/release/check_version.py` checks the tag against `Cargo.toml` and prints its channel.

## What a release builds

| job | artefact |
|---|---|
| `sdist` | the source distribution |
| `wheels` | one abi3 wheel per platform, built by [cibuildwheel](https://cibuildwheel.pypa.io) |
| `wheels-windows` | the Windows wheel, built after `wheels` because it embeds the Triton PTX from the Linux x86_64 job |
| `pypi` | uploads the wheels and sdist, with trusted publishing |
| `crates` | the workspace crates in dependency order (`ci/release/publish_crates.py`, which skips versions already published, so a rerun finishes an interrupted release), with trusted publishing |
| `github` | a draft GitHub release with every artefact attached |

| wheel | build | image |
|---|---|---|
| Linux x86_64, aarch64 | CUDA loaded at run time | `manylinux_2_28` (glibc 2.28) |
| Windows x64 | CUDA loaded at run time | `windows-2022`, MSVC |
| macOS arm64 | the same, running the CPU paths since macOS has no NVIDIA driver | macOS 11+ |

cibuildwheel reads `[tool.cibuildwheel]` in `python/pyproject.toml` and runs every Linux build in its
pinned `manylinux_2_28` image. The setting `dependency-versions = "pinned"` fixes the image digest for each
cibuildwheel release. Each Linux wheel goes through five steps.

1. `ci/release/before-all-linux.sh` runs once per container. It builds the native dependencies from source
   with `ci/release/build-deps.sh`: dav1d, libjpeg-turbo, and an LGPL FFmpeg with only libavcodec,
   libavutil and the H.264, HEVC and dav1d decoders. It copies their licence texts into the package. It
   installs Rust and the build-time parts of the CUDA toolkit, which are `nvcc` for version detection and
   the NVTX and NVRTC headers. It then builds and installs a first forebay, which compiles the built-in
   Triton kernels to compute 7.5 PTX. This needs no GPU, because PTX does not depend on the host.
2. maturin builds the CUDA extension with that PTX embedded through `FOREBAY_TRITON_BASELINE`, and strips
   it.
3. `auditwheel repair` bundles the native dependencies into `forebay.libs` and tags the wheel
   `manylinux_2_28`. CUDA's own libraries are never bundled, because they are loaded with `dlopen`.
4. `ci/release/check_wheel.py` rejects a wheel that bundles a GPL library or an unexpected one, lacks the
   bundled licences, or exceeds PyPI's 100 MiB limit. On a tag, it also rejects a wheel whose version is
   not the tag's.
5. `ci/release/smoke.py` runs against the wheel, installed in a clean environment without torch, JAX or a
   GPU.

The Windows wheel follows the same steps. `ci/release/before-all-windows.ps1` installs protoc and NASM and
runs `build-deps.sh` in MSYS2 with MSVC, through `ci/release/build-deps-windows.ps1`, with the same sources
and configuration. The Linux x86_64 job hands over its Triton PTX as `triton-baseline.tar.gz`, and
`delvewheel repair` bundles the DLLs into `forebay.libs`.

Every action is pinned to a commit SHA, and `dependency-versions = "pinned"` pins cibuildwheel's own tools.

The same build runs locally from a clean checkout, with Docker and nothing else installed.

```sh
pipx run cibuildwheel --platform linux --archs x86_64 --output-dir dist python   # (aarch64 on an arm64 host)
```

## Cutting a release

1. Set the version in `Cargo.toml`, in `[workspace.package]` and in the `forebay-*` entries of
   `[workspace.dependencies]`. In `CHANGELOG.md`, rename `[Unreleased]` to `[<version>] - <date>`, using the PEP 440
   version (`0.1.0rc2`), start a new empty `[Unreleased]` above it, and update the compare links at the end. Commit.
   The release workflow refuses a final or pre-release tag whose version has no notes.
2. For a dry run, optionally run the workflow by hand (Actions > release > Run workflow). Pull requests
   that touch the release machinery also run it.
3. Tag and push with `git tag v0.1.0 && git push origin v0.1.0`.
4. When every artefact has built, approve the `pypi` and `crates-io` deployments on the run's page. The uploads
   wait until you do.
5. Check the draft GitHub release, then publish it. Its notes are the version's `CHANGELOG.md` section, and a
   pre-release is marked as one, so it never shows as the latest release.

## Documentation

Read the Docs builds the site from `.readthedocs.yaml`, at https://forebay.readthedocs.io: `latest` from `main`, a
version for each release tag, and `stable` for the newest final release. It rebuilds on every push and tag through
its GitHub webhook, so the release workflow has no documentation job. The build is the strict build CI runs, from
`docs/requirements.txt`.

To set it up once: import the repository at readthedocs.org (signed in with GitHub), keep the project name
`forebay`, and add an automation rule that activates new tags matching `^v` as versions.

## Switching publishing on

Do this once, before the first release.

- **PyPI.** Register a trusted publisher for the project, with owner `patricksnape`, repository `forebay`,
  workflow `release.yml` and environment `pypi`.
- **crates.io.** Publish the first version of each crate by hand, because crates.io configures trusted
  publishing per existing crate. Then add the trusted publisher for workflow `release.yml` and environment
  `crates-io`.
- **GitHub.** Create the environments `pypi` and `crates-io`, each deployable only from tags matching `v*`,
  and add yourself as a required reviewer of each. A release tag then builds and checks everything, and each
  upload waits for that approval on the run's page.
