"""The release tag matches the version every artefact carries, and says where the release goes.

    python ci/release/check_version.py v0.1.0            # exits non-zero on a mismatch
    python ci/release/check_version.py --channel v0.1.0  # also prints the channel: final, pre or dev

The single source of the version is `[workspace.package] version` in the root Cargo.toml: the Rust crates
inherit it (`version.workspace = true`), the internal `[workspace.dependencies]` pin it (`=x` or `x`), and the
Python package's version is read from the extension crate by maturin (`dynamic = ["version"]`). Tags are
`v<version>` in PEP 440, which maturin derives from the SemVer version: `0.1.0-rc.1` is `0.1.0rc1`,
`0.1.0-alpha.1` is `0.1.0a1`, `0.1.0-dev.0` is `0.1.0.dev0`, `0.1.0-rc.1.dev.2` is `0.1.0rc1.dev2`.

The channel decides what a tag publishes:

- `final` (`v0.1.0`): PyPI and crates.io;
- `pre` (`v0.1.0rc1`, `a`, `b`): the same full release, which pip installs only with `--pre` and cargo only for a
  requirement that names the pre-release;
- `dev` (any `.devN`, such as `v0.1.0.dev0` or `v0.1.0rc1.dev2`): nothing; the workflow builds and checks it.
"""
from __future__ import annotations

import re
import sys
import tomllib

_PRE = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "rc": "rc"}


def pep440(semver: str) -> str:
    """The PEP 440 version maturin gives a SemVer version."""
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-([0-9A-Za-z.]+))?", semver)
    if m is None:
        raise ValueError(f"not a SemVer version: {semver!r}")
    out, parts = m.group(1), (m.group(2) or "").split(".") if m.group(2) else []
    if len(parts) % 2:
        raise ValueError(f"pre-release of {semver!r} is not (label, number) pairs")
    for label, num in zip(parts[::2], parts[1::2]):
        if label in _PRE:
            out += f"{_PRE[label]}{int(num)}"
        elif label == "dev":
            out += f".dev{int(num)}"
        else:
            raise ValueError(f"unknown pre-release label {label!r} in {semver!r}")
    return out


def channel(version: str) -> str:
    """`final`, `pre` or `dev` for a PEP 440 version."""
    if re.search(r"\.dev\d+$", version):
        return "dev"
    if re.search(r"(a|b|rc)\d+$", version):
        return "pre"
    return "final"


def main(argv: list[str]) -> int:
    show = "--channel" in argv
    tag = next(a for a in argv if a != "--channel")
    with open("Cargo.toml", "rb") as f:
        root = tomllib.load(f)
    version = root["workspace"]["package"]["version"]
    want = tag.removeprefix("refs/tags/").removeprefix("v")
    errors = []
    try:
        have = pep440(version)
    except ValueError as e:
        errors.append(str(e))
        have = version
    if have != want:
        errors.append(f"tag {tag} != workspace version {version} (PEP 440 {have})")
    for name, dep in root["workspace"].get("dependencies", {}).items():
        if name.startswith("forebay-") and str(dep.get("version", "")).removeprefix("=") != version:
            errors.append(f"[workspace.dependencies] {name} pins {dep.get('version')}, not {version}")
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    if errors:
        return 1
    print(channel(want) if show else f"version {version} (tag {tag}, channel {channel(want)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
