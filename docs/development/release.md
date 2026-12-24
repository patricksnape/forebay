# Releasing

To release Forebay, you push a tag. `.github/workflows/release.yml` builds and checks
every artefact on every run. It publishes only from a release tag, and only after the
maintainer approves each upload.

Follow the [runbook](#runbook) to make a release. The sections after it describe the
machinery.

## Rules

- **Every final release is preceded by a release candidate.** Tag `vX.Y.ZrcN` first,
  install it from PyPI and crates.io, and only then tag `vX.Y.Z`. A release candidate is a
  full release, so it exercises every step a final release will take.
- **A final release is the last release candidate's code.** Between the last rc and the
  final tag, the only change is the version and the changelog. Any other fix means another
  rc.
- **A version is published once.** PyPI and crates.io never accept the same version twice,
  and a published release can only be yanked, not replaced. Never move, delete or reuse a
  tag that reached either registry; fix forward with the next version.
- **Tags are signed and annotated**: `git tag -s vX.Y.Z -m "forebay X.Y.Z"`. Commits on
  `main` are signed too, as the branch's ruleset requires.
- **Every release has notes.** The workflow refuses a final or pre-release tag whose
  version has no `CHANGELOG.md` section.
- **To test the release machinery itself, use a dev tag** (`vX.Y.Z.devN`), which builds
  and checks everything and uploads to TestPyPI only, or a manual run of the workflow,
  which builds and checks everything and uploads nothing.

## Runbook

### While developing

Add each user-visible change to the `[Unreleased]` section of `CHANGELOG.md` as it lands,
under Added, Changed, Deprecated, Removed, Fixed or Security. The release notes are this
section, so write for someone upgrading.

### Cutting a release candidate

1. **Check `main`.** CI is green on the commit you will release. If a change touched the
   release machinery (`.github/workflows/release.yml`, `ci/release/`,
   `python/pyproject.toml`), run the release workflow by hand first (Actions > release >
   Run workflow): a dry run builds every wheel and publishes nothing.
2. **Bump the version.** `python ci/release/bump.py X.Y.ZrcN` sets the version in
   `Cargo.toml` and `Cargo.lock`, turns `[Unreleased]` into the version's section, and
   updates the version shown in the install docs. It refuses an empty `[Unreleased]`.
   Review `git diff`, then commit and push: `git commit -am "Version X.Y.ZrcN"`.
3. **Tag and push.**
   `git tag -s vX.Y.ZrcN -m "forebay X.Y.ZrcN" && git push origin vX.Y.ZrcN`. The workflow
   checks the tag against `Cargo.toml` and the changelog before it builds anything.
4. **Approve the uploads.** When every artefact has built (about 40 minutes), the run's
   page shows "Review deployments" for `pypi` and `crates-io`. Approve both. Nothing is
   uploaded before.
5. **Verify** the release, as below.
6. **Publish the GitHub release.** The workflow leaves a draft, marked as a pre-release,
   with the changelog section as its notes and every artefact attached. Check it, then
   publish it.

### Promoting a release candidate to a final release

When a release candidate has been verified and used without a blocking problem, release
its code as `X.Y.Z`:

1. Write the final release's notes in `[Unreleased]`: every change since the previous
   final release, gathered from the release candidates' sections, which stay in place as a
   record.
2. Follow steps 2 to 6 above with the version `X.Y.Z`: `python ci/release/bump.py X.Y.Z`,
   commit, then tag `vX.Y.Z`. The draft GitHub release is then a full release, and Read
   the Docs points `stable` at it.

### Verifying a release

- **PyPI**: the project page lists the sdist and a wheel for Linux x86_64, Linux aarch64,
  macOS arm64 and Windows x64. In a clean environment,
  `pip install --pre forebay==X.Y.ZrcN` (no `--pre` for a final release) installs a wheel,
  and `python -c "import forebay; print(forebay.__version__)"` prints the version.
- **crates.io**: each `forebay-*` crate shows the version (`X.Y.Z-rc.N`);
  `python ci/release/publish_crates.py --dry-run` reports every one as already published.
- **Documentation**: Read the Docs lists the tag as a version, and its build succeeded.
- **GitHub**: the draft release has the notes and the artefacts.
- **A dev tag**: TestPyPI lists the version, and it installs from there in a clean
  environment with
  `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ forebay==X.Y.Z.devN`
  (the extra index supplies numpy, which TestPyPI does not carry).

### When something goes wrong

- **A build or check fails before the approval.** Nothing has been published. Fix the
  cause on `main` and release the next rc number. Leave the failed tag in place, so that
  the tags show what happened.
- **An upload fails partway**, for example on a network error or crates.io's rate limit
  for new crates. Rerun the failed job from the run's page. The PyPI upload skips files
  already there, and `publish_crates.py` skips crate versions already published, so the
  rerun finishes the release.
- **A published release is broken.** Yank it, on PyPI from the project's release page and
  on crates.io with `cargo yank --version X.Y.Z-rc.N forebay-<crate>` for each crate.
  Pinned users keep working, and new resolutions skip it. Then fix forward with the next
  version, and say in its changelog entry what the yanked one broke.

## Versions

There is one version, `[workspace.package] version` in the root `Cargo.toml`. The Rust
crates inherit it, the internal `[workspace.dependencies]` pin it, and maturin gives the
Python package the same version. A tag is `v<version>`, for example `v0.1.0`. A
pre-release uses PEP 440 in the tag (`v0.1.0rc1`) and SemVer in `Cargo.toml`
(`0.1.0-rc.1`). The tag's *channel* decides what it publishes.

| Tag | Channel | Publishes |
|---|---|---|
| `v0.1.0` | final | PyPI and crates.io |
| `v0.1.0rc1`, `v0.1.0a1`, `v0.1.0b1` | pre | PyPI and crates.io, so a release candidate is a full release; pip installs it only with `--pre`, and cargo only for a requirement that names the pre-release |
| `v0.1.0.dev0`, `v0.1.0rc1.dev2` | dev | TestPyPI only, with no approval step: it tests the upload, the package page and installing from an index, without reaching PyPI. No crates (crates.io has no test registry) and no GitHub release |

`ci/release/check_version.py` checks the tag against `Cargo.toml` and prints its channel.

## What a release builds

| Job | Artefact |
|---|---|
| `sdist` | the source distribution |
| `triton-baseline` | the built-in Triton kernels compiled once to compute 7.5 PTX, which the Linux and Windows wheels embed |
| `wheels` | the Linux wheels (x86_64, aarch64), built by [cibuildwheel](https://cibuildwheel.pypa.io) after `triton-baseline` |
| `wheels-macos` | the macOS arm64 wheels, which embed no PTX and start at once |
| `wheels-windows` | the Windows x64 wheels, built after `triton-baseline` |
| `pypi` | uploads the wheels and sdist, with trusted publishing, skipping files already on PyPI so that a rerun finishes an interrupted upload |
| `crates` | the workspace crates in dependency order (`ci/release/publish_crates.py`, which skips versions already published, so a rerun finishes an interrupted release), with trusted publishing |
| `github` | a draft GitHub release with every artefact attached and the version's `CHANGELOG.md` section as its notes, marked as a pre-release for a pre tag |

Each wheel is its own job. There is one for each platform and CPython build: `cp312` for
the abi3 wheel, `cp314t` and `cp315t`. The builds run in parallel. If one fails, "Re-run
failed jobs" retries it alone, and the wheels that passed keep their artefacts.

### The wheels

| Wheel | Build | Image |
|---|---|---|
| Linux x86_64, aarch64 | CUDA loaded at run time | `manylinux_2_28` (glibc 2.28) |
| Windows x64 | CUDA loaded at run time | `windows-2022`, MSVC |
| macOS arm64 | the same, running the CPU paths since macOS has no NVIDIA driver | macOS 11+ |

Three wheels per platform cover the whole matrix.

- **One `cp312-abi3` wheel** installs on CPython 3.12 and every later version.
- **One wheel for each free-threaded CPython**, `cp314t` and `cp315t`, which the stable
  ABI does not cover. These builds reuse the platform job's compiled dependencies, so each
  adds mostly its final link.

Every wheel serves CUDA 12, CUDA 13 and machines without a GPU, because CUDA's libraries
are loaded at run time. The `cu12` and `cu13` extras choose NVIDIA's runtime wheels.

### How a Linux wheel is built

cibuildwheel reads `[tool.cibuildwheel]` in `python/pyproject.toml` and runs every Linux
build in its pinned `manylinux_2_28` image. The setting `dependency-versions = "pinned"`
fixes the image digest for each cibuildwheel release. Each Linux wheel goes through five
steps.

1. `ci/release/before-all-linux.sh` runs once per container. It builds the native
   dependencies from source with `ci/release/build-deps.sh`: dav1d, libjpeg-turbo, and an
   LGPL FFmpeg with only libavcodec, libavutil and the H.264, HEVC, dav1d (AV1), VP9, VP8
   and MPEG-4 Part 2 decoders. It copies their licence texts into the package. It installs
   Rust and the build-time parts of the CUDA toolkit, which are `nvcc` for version
   detection and the NVTX and NVRTC headers. The `triton-baseline` job runs the same
   script in the same image, where it also builds and installs an unoptimised Forebay,
   which compiles the built-in Triton kernels to compute 7.5 PTX. This needs no GPU,
   because PTX does not depend on the host. The wheel jobs receive that PTX, and the
   script skips the step.
2. maturin builds the CUDA extension with that PTX embedded through
   `FOREBAY_TRITON_BASELINE`, and strips it.
3. `auditwheel repair` bundles the native dependencies into `forebay.libs` and tags the
   wheel `manylinux_2_28`. CUDA's own libraries are never bundled, because they are loaded
   with `dlopen`.
4. `ci/release/check_wheel.py` rejects a wheel that bundles a GPL library or an unexpected
   one, lacks the bundled licences, or exceeds PyPI's 100 MiB limit. On a tag, it also
   rejects a wheel whose version is not the tag's.
5. `ci/release/smoke.py` runs against the wheel, installed in a clean environment without
   torch, JAX or a GPU.

### Windows and macOS

The Windows wheel follows the same steps. `ci/release/before-all-windows.ps1` installs
protoc and NASM and runs `build-deps.sh` in MSYS2 with MSVC, through
`ci/release/build-deps-windows.ps1`, with the same sources and configuration. It embeds
the `triton-baseline` job's PTX, and `delvewheel repair` bundles the DLLs into
`forebay.libs`.

The macOS and Windows jobs compile through [sccache](https://github.com/mozilla/sccache),
which keeps compiled dependencies in the Actions cache between runs, so a release rebuilds
only what changed and the final link.

### Pinning, and building locally

Every action is pinned to a commit SHA, and `dependency-versions = "pinned"` pins
cibuildwheel's own tools.

The same build runs locally from a clean checkout, with Docker and nothing else installed.
See [Building from source](building.md#in-the-release-container-linux-docker-only).

```sh
pipx run cibuildwheel --platform linux --archs x86_64 --output-dir dist python   # (aarch64 on an arm64 host)
```

## Documentation

Read the Docs builds the site from `.readthedocs.yaml`, at https://forebay.readthedocs.io.

| Version | Built from |
|---|---|
| `latest` | `main` |
| One per release | Its release tag |
| `stable` | The newest final release |

It rebuilds on every push and tag through its GitHub webhook, so the release workflow has
no documentation job. The build is the strict build that CI runs, from
`docs/requirements.txt`.

To set it up once: import the repository at readthedocs.org (signed in with GitHub), keep
the project name `forebay`, and add an automation rule that activates new tags matching
`^v` as versions.

## Switching publishing on

Do this once, before the first release.

- **PyPI.** Register a trusted publisher for the project, with owner `patricksnape`,
  repository `forebay`, workflow `release.yml` and environment `pypi`.
- **TestPyPI.** The same at test.pypi.org, with environment `testpypi`, as a pending
  publisher until the first dev tag creates the project there.
- **crates.io.** Publish the first version of each crate by hand, because crates.io
  configures trusted publishing per existing crate. Then add the trusted publisher for
  workflow `release.yml` and environment `crates-io`.
- **GitHub.** Create the environments `pypi`, `testpypi` and `crates-io`, each deployable
  only from tags matching `v*`, and add yourself as a required reviewer of `pypi` and
  `crates-io`. A release tag then builds and checks everything, and each upload waits for
  that approval on the run's page.
