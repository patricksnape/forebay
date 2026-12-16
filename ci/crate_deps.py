"""Check the workspace's crate dependency rules: which forebay crates each crate may build on.

    python3 ci/crate_deps.py

Reads `cargo metadata` and fails, listing every broken rule, when a crate reaches a forebay crate its rule does not
allow. A crate's forebay dependencies are followed transitively, through every kind (normal, build and dev): a
dev-dependency is built for the crate's own tests, so it counts too. A rule that names a crate the workspace does not
have fails as well, so a renamed crate cannot leave its rule checking nothing.

Each rule is data in `RULES`: the crates it covers and the forebay crates they may reach (`allow`, everything else
refused) or must never reach (`deny`, everything else allowed).
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    """The forebay crates that `crates` may reach."""

    why: str
    crates: tuple[str, ...]
    allow: frozenset[str] | None = None
    deny: frozenset[str] = field(default_factory=frozenset)

    def refuses(self, dep: str) -> bool:
        """Whether a crate of this rule may not reach `dep`."""
        return (self.allow is not None and dep not in self.allow) or dep in self.deny


# The format crates (each an engine or a decoder with its prepared spec). A new format crate joins this list.
FORMATS = ("forebay-engine", "forebay-image", "forebay-video", "forebay-tensor", "forebay-tokens", "forebay-audio", "forebay-zarr", "forebay-pointcloud")

RULES = (
    Rule(
        why="the neutral source interface depends on no forebay crate but forebay-core",
        crates=("forebay-source",),
        allow=frozenset({"forebay-core"}),
    ),
    Rule(
        why="a CPU decoder crate depends on forebay-source alone",
        crates=("forebay-pointcloud",),
        allow=frozenset({"forebay-source", "forebay-core"}),
    ),
    Rule(
        why="codecs sit below engines: forebay-codec depends on no forebay crate but forebay-core",
        crates=("forebay-codec",),
        allow=frozenset({"forebay-core"}),
    ),
    Rule(
        why="forebay-gpu knows nothing of plans, indexes or manifests: it depends on no forebay crate but forebay-core",
        crates=("forebay-gpu",),
        allow=frozenset({"forebay-core"}),
    ),
    Rule(
        why="the runtime services sit below the formats, the engines and the pipeline, on the planning and service"
        " crates",
        crates=("forebay-runtime",),
        allow=frozenset(
            {
                "forebay-core",
                "forebay-io",
                "forebay-gpu",
                "forebay-plan",
                "forebay-manifest",
                "forebay-source",
            }
        ),
    ),
    Rule(
        why="the pipeline orchestrates engines through the neutral source interface: it depends on no forebay crate"
        " but forebay-source and forebay-core",
        crates=("forebay-pipeline",),
        allow=frozenset({"forebay-source", "forebay-core"}),
    ),
    Rule(
        why="the augment stages and their executors serve every format: forebay-augment depends on no format and"
        " not on the pipeline",
        crates=("forebay-augment",),
        deny=frozenset({"forebay-pipeline", *FORMATS}),
    ),
    *(
        Rule(
            why="a format never depends on the pipeline, the augment stages or another format: the Python extension"
            " wires them together",
            crates=(fmt,),
            deny=frozenset({"forebay-pipeline", "forebay-augment", *FORMATS}) - {fmt},
        )
        for fmt in FORMATS
    ),
)


def workspace_deps(metadata: dict[str, object]) -> dict[str, set[str]]:
    """Each workspace crate's direct dependencies on other workspace crates, of every kind."""
    packages = metadata["packages"]
    assert isinstance(packages, list)
    names = {p["name"] for p in packages}
    return {
        p["name"]: {d["name"] for d in p["dependencies"] if d["name"] in names}
        for p in packages
    }


def reached(deps: dict[str, set[str]], crate: str) -> set[str]:
    """The workspace crates `crate` builds on, directly or through others."""
    seen: set[str] = set()
    todo = list(deps[crate])
    while todo:
        d = todo.pop()
        if d not in seen:
            seen.add(d)
            todo.extend(deps[d])
    return seen


def violations(deps: dict[str, set[str]], rules: tuple[Rule, ...]) -> list[str]:
    """Every broken rule, one line each."""
    out = []
    for rule in rules:
        for crate in rule.crates:
            if crate not in deps:
                out.append(
                    f"{crate}: no such crate in the workspace (rule: {rule.why})"
                )
                continue
            for dep in sorted(reached(deps, crate)):
                if rule.refuses(dep):
                    out.append(f"{crate} depends on {dep} ({rule.why})")
    return out


def main() -> int:
    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--no-deps"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    found = violations(workspace_deps(metadata), RULES)
    for line in found:
        print(line, file=sys.stderr)
    if found:
        return 1
    print(f"crate dependency rules: {len(RULES)} rules hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
