"""Publish the workspace's crates to crates.io in dependency order, skipping versions already there.

    python ci/release/publish_crates.py            # publish (CARGO_REGISTRY_TOKEN from the environment)
    python ci/release/publish_crates.py --dry-run  # print the order and what would be published

The order comes from `cargo metadata`: a crate is published after every workspace crate it depends on, dev-dependencies
included (cargo checks them against crates.io too). A crate whose
version is already on crates.io is skipped, so a release that stopped partway (a rate limit, a network error) can
be run again and finishes the rest. Crates with `publish = false` (the Python extension) are left out.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

AGENT = "forebay-release (https://github.com/patricksnape/forebay)"


def workspace_crates() -> list[dict]:
    """The publishable workspace crates in dependency order."""
    meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps"], check=True,
                                     capture_output=True, text=True).stdout)
    crates = {p["name"]: p for p in meta["packages"] if p.get("publish") != []}
    order: list[str] = []

    def visit(name: str, path: tuple[str, ...]) -> None:
        if name in order:
            return
        if name in path:
            raise SystemExit(f"dependency cycle: {' -> '.join(path + (name,))}")
        for dep in crates[name]["dependencies"]:
            # (dev-dependencies too: `cargo publish` resolves every dependency with a version on crates.io,
            # dev ones included, so forebay-cuda's dev-dependency forebay-image must be published first)
            if dep["name"] in crates and dep.get("req", "*") != "*":
                visit(dep["name"], path + (name,))
        order.append(name)

    for name in sorted(crates):
        visit(name, ())
    return [crates[n] for n in order]


def published(name: str, version: str) -> bool:
    """Whether crates.io has `version` of `name`."""
    req = urllib.request.Request(f"https://crates.io/api/v1/crates/{name}/{version}", headers={"User-Agent": AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30):
                return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if attempt == 4:
                raise
        except urllib.error.URLError:
            if attempt == 4:
                raise
        time.sleep(5 * (attempt + 1))
    return False


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    for c in workspace_crates():
        name, version = c["name"], c["version"]
        if published(name, version):
            print(f"skip    {name} {version} (already on crates.io)")
            continue
        print(f"{'would publish' if dry else 'publish'} {name} {version}", flush=True)
        if not dry:
            # (--no-verify: the CUDA crates need the CUDA toolkit and native libraries to build; CI's engine job
            # builds and tests them on every commit)
            subprocess.run(["cargo", "publish", "-p", name, "--no-verify"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
