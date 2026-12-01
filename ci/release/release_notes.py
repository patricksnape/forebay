"""Print a release's notes: its section of CHANGELOG.md. Exits non-zero if the changelog has no section for it.

    python ci/release/release_notes.py v0.1.0rc2            # the section's body, for the GitHub release
    python ci/release/release_notes.py v0.1.0rc2 --check    # only check that it exists and is not empty

A section starts at a heading `## [<version>]` (the PEP 440 version, without the tag's `v`) and ends at the next
`## ` heading. The release workflow checks a final or pre-release tag with --check before building anything, so a
release cannot go out without notes.
"""
from __future__ import annotations

import re
import sys


def section(changelog: str, version: str) -> str | None:
    """The body of `version`'s section, or None when there is none."""
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## |\Z)", changelog, re.MULTILINE | re.DOTALL)
    if m is None:
        return None
    # (the reference-link definitions at the end of the file are not part of the last section)
    body = re.sub(r"^\[[^\]]+\]: \S+\s*$", "", m.group(1), flags=re.MULTILINE)
    return body.strip()


def main(argv: list[str]) -> int:
    check = "--check" in argv
    tag = next(a for a in argv if a != "--check")
    version = tag.removeprefix("refs/tags/").removeprefix("v")
    with open("CHANGELOG.md", encoding="utf-8") as f:
        body = section(f.read(), version)
    if not body:
        print(f"ERROR CHANGELOG.md has no notes for {version}: add a '## [{version}] - <date>' section "
              f"(rename [Unreleased] when cutting the release)", file=sys.stderr)
        return 1
    if not check:
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
