"""Set the release version everywhere and turn the changelog's [Unreleased] section into the version's notes.

    python ci/release/bump.py 0.2.0rc1      # PEP 440: 0.2.0, 0.2.0rc1, 0.2.0a1, 0.2.0b2, 0.2.0.dev0
    python ci/release/bump.py 0.2.0rc1 --date 2027-01-15

It updates, in one step:

- `Cargo.toml`: `[workspace.package] version` and the exact pins of the internal `[workspace.dependencies]`, in
  SemVer (`0.2.0-rc.1`), which every crate and the Python package take their version from;
- `Cargo.lock`: the workspace crates' entries only (`cargo update --workspace`);
- `CHANGELOG.md`, for a final or pre-release: `[Unreleased]` becomes `[<version>] - <date>`, a new empty
  `[Unreleased]` goes above it, and the compare links at the end follow. It refuses an empty `[Unreleased]`: a
  release needs notes. A dev version leaves the changelog alone, since it goes to TestPyPI only;
- the example output in `docs/getting-started/install.md`, which prints the version;
- the Claude Code plugin's `version` in `plugins/forebay/.claude-plugin/plugin.json`, in SemVer (users of the
  plugin receive updates when it changes).

It then checks the result with check_version.py and, for a final or pre-release, release_notes.py. Nothing is
committed: review the diff, then commit it.
"""
from __future__ import annotations

import datetime
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_version import channel, pep440

REPO = Path(__file__).resolve().parents[2]
_PRE = {"a": "alpha", "b": "beta", "rc": "rc"}


def semver(version: str) -> str:
    """The SemVer (Cargo) form of a PEP 440 version, the inverse of check_version.pep440."""
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?(?:\.dev(\d+))?", version)
    if m is None:
        raise SystemExit(f"{version!r}: use X.Y.Z with an optional aN, bN or rcN and an optional .devN")
    base, label, num, dev = m.groups()
    parts = []
    if label:
        parts += [_PRE[label], str(int(num))]
    if dev is not None:
        parts += ["dev", str(int(dev))]
    out = base + ("-" + ".".join(parts) if parts else "")
    assert pep440(out) == version, (out, version)
    return out


def bump_cargo(version: str) -> str:
    """Set the workspace version and the internal pins; return the previous version."""
    p = REPO / "Cargo.toml"
    s = p.read_text()
    m = re.search(r'(?m)^\[workspace\.package\]\n(?:[^\[]*?\n)?version = "([^"]+)"', s)
    if m is None:
        raise SystemExit("Cargo.toml: no [workspace.package] version")
    old = m.group(1)
    s = s.replace(f'version = "{old}"', f'version = "{version}"', 1)
    s, n = re.subn(rf'(forebay-[a-z]+ = \{{ path = "[^"]+", version = )"={re.escape(old)}"', rf'\1"={version}"', s)
    if n == 0:
        raise SystemExit(f"Cargo.toml: no internal dependency pins at ={old}")
    p.write_text(s)
    return old


def check_changelog(version: str) -> None:
    """Refuse a release without notes, or one the changelog already has."""
    s = (REPO / "CHANGELOG.md").read_text()
    m = re.search(r"(?ms)^## \[Unreleased\]\n(.*?)(?=^## \[)", s)
    if m is None or not m.group(1).strip():
        raise SystemExit("CHANGELOG.md: [Unreleased] is empty; write the release's notes there first")
    if re.search(rf"(?m)^## \[{re.escape(version)}\]", s):
        raise SystemExit(f"CHANGELOG.md already has a [{version}] section")


def bump_changelog(version: str, date: str) -> None:
    p = REPO / "CHANGELOG.md"
    s = p.read_text()
    s = s.replace("## [Unreleased]\n", f"## [Unreleased]\n\n## [{version}] - {date}\n", 1)
    link = re.search(r"(?m)^\[Unreleased\]: (https://github\.com/[^/]+/[^/]+)/compare/(\S+)\.\.\.HEAD$", s)
    if link:
        repo, base = link.groups()
        s = s.replace(link.group(0), f"[Unreleased]: {repo}/compare/v{version}...HEAD\n"
                                     f"[{version}]: {repo}/compare/{base}...v{version}", 1)
    p.write_text(s)


def bump_docs(version: str) -> None:
    p = REPO / "docs/getting-started/install.md"
    s = p.read_text()
    s2 = re.sub(r"(?m)^forebay \S+, (\d+ CPU cores)$", rf"forebay {version}, \1", s)
    if s2 != s:
        p.write_text(s2)


def bump_plugin(cargo: str) -> None:
    p = REPO / "plugins/forebay/.claude-plugin/plugin.json"
    s = p.read_text()
    s2 = re.sub(r'("version":\s*")[^"]*(")', rf"\g<1>{cargo}\g<2>", s, count=1)
    if s2 == s and f'"version": "{cargo}"' not in s:
        raise SystemExit(f"{p}: no version field")
    p.write_text(s2)


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    version = argv[0].removeprefix("v")
    date = argv[argv.index("--date") + 1] if "--date" in argv else datetime.date.today().isoformat()
    cargo = semver(version)
    kind = channel(version)
    if kind != "dev":
        check_changelog(version)  # (every check before the first write: a refusal leaves the tree as it was)
    old = bump_cargo(cargo)
    subprocess.run(["cargo", "update", "--workspace", "--quiet"], cwd=REPO, check=True)
    if kind != "dev":
        bump_changelog(version, date)
    bump_docs(version)
    bump_plugin(cargo)
    subprocess.run([sys.executable, "ci/release/check_version.py", f"v{version}"], cwd=REPO, check=True)
    if kind != "dev":
        subprocess.run([sys.executable, "ci/release/release_notes.py", f"v{version}", "--check"], cwd=REPO, check=True)
    print(f"{pep440(old)} -> {version} ({kind}); review `git diff`, commit, then tag v{version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
