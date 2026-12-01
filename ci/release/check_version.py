"""The release tag matches the version every artefact carries.

    python ci/release/check_version.py v0.1.0      # or 0.1.0; exits non-zero on a mismatch

The single source of the version is `[workspace.package] version` in the root Cargo.toml: the Rust crates
inherit it (`version.workspace = true`), the internal `[workspace.dependencies]` pin it, and the Python
package's version is read from the extension crate by maturin (`dynamic = ["version"]`). Tags are
`v<version>`; a pre-release (`v0.1.0rc1`, PEP 440) goes to PyPI as well, but its crates are not published."""
from __future__ import annotations

import re
import sys
import tomllib


def main(tag: str) -> int:
    with open("Cargo.toml", "rb") as f:
        root = tomllib.load(f)
    version = root["workspace"]["package"]["version"]
    want = tag.removeprefix("refs/tags/").removeprefix("v")
    errors = []
    cargo_want = re.sub(r"(\d)(a|b|rc)(\d+)$", r"\1-\2.\3", want)  # PEP 440 0.1.0rc1 <-> SemVer 0.1.0-rc.1
    if version != cargo_want:
        errors.append(f"tag {tag} != workspace version {version} (expected {cargo_want})")
    for name, dep in root["workspace"].get("dependencies", {}).items():
        if name.startswith("forebay-") and dep.get("version") != version:
            errors.append(f"[workspace.dependencies] {name} pins {dep.get('version')}, not {version}")
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    if not errors:
        print(f"version {version} (tag {tag})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
