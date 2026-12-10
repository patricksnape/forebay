"""Path templates: fields read from where a file sits (`forebay.index.Template`)."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

_TOKEN = re.compile(r"\*\*/|\*\*|\{([^{}]*)\}")
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass(frozen=True)
class Template:
    """How to read a file's fields from its path, such as its class and session.

    The pattern is matched against each file's path below `root`. Each named field becomes a column of the row,
    so the plan can filter, weight and group by it (`Plan(where="session = 's1'")`, `Balance("session")`).

    | in the pattern | matches |
    |---|---|
    | `{name}` | one path segment, or part of one (`frame_{n}.jpg`): a string column |
    | `{name:d}`, `{name:f}` | an integer or a number: an integer or float column |
    | `{name:**}` | several segments: a string column |
    | `{_}` | one segment, not kept |
    | `**/`, a final `**` | any number of directories, or the rest of the path |
    | anything else | itself |

    `forebay.index.IMAGE_FOLDER` and `forebay.index.PARENT` are the common layouts. Every path must match: one that
    does not raises an error naming it.

    Args:
        pattern: The pattern, for example `"{class}/{session}/{frame:d}.jpg"`.
        label: A field to turn into labels: the row's `label` is its code and `class` its name, as torchvision's
            `ImageFolder` gives them. Codes follow `classes`, else the sorted names.
        classes: The class names in code order, for example another split's (`forebay.Dataset(train).classes`), so
            a validation split's codes match training's. A name outside them raises an error.
        root: What paths are relative to. `None`: the glob's fixed prefix, or the common directory of a list of
            paths. `""`: the whole path.
    """
    pattern: str
    label: str | None = None
    classes: Sequence[str] | None = None
    root: str | None = None
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)
    _kinds: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        out, kinds, at = [], {}, 0
        for m in _TOKEN.finditer(self.pattern):
            out.append(re.escape(self.pattern[at:m.start()]))
            at = m.end()
            tok = m.group(0)
            if tok == "**/":
                out.append("(?:.*/)?")
                continue
            if tok == "**":
                out.append(".*")
                continue
            name, _, spec = (m.group(1) or "").partition(":")
            if name == "_" and not spec:
                out.append("[^/]+?")
                continue
            if not name.isidentifier() or name in kinds:
                raise ValueError(f"Template({self.pattern!r}): field {name!r} is not a name, or is named twice")
            if spec not in ("", "d", "f", "**"):
                raise ValueError(f"Template({self.pattern!r}): {{{name}:{spec}}}: the format is :d, :f or :**")
            kinds[name] = {"": "str", "**": "str", "d": "int", "f": "float"}[spec]
            body = {"": "[^/]+?", "**": ".+?", "d": r"[-+]?\d+", "f": _FLOAT}[spec]
            out.append(f"(?P<{name}>{body})")
        out.append(re.escape(self.pattern[at:]))
        if self.label is not None and self.label not in kinds:
            raise ValueError(f"Template({self.pattern!r}): label {self.label!r} is not one of its fields {list(kinds)}")
        reserved = {"label", "class"} if self.label is not None else set()
        clash = reserved & (set(kinds) - {self.label})
        if clash:
            raise ValueError(f"Template({self.pattern!r}): {sorted(clash)} name the label columns; rename the field")
        object.__setattr__(self, "_regex", re.compile("".join(out)))
        object.__setattr__(self, "_kinds", kinds)

    def columns_named(self) -> list[str]:
        """Return the names of the columns this template adds (`label` and `class` for its label field)."""
        named = [k for k in self._kinds if k != self.label]
        return (["label", "class"] if self.label is not None else []) + named

    def columns(self, paths: Sequence[str], root: str) -> dict[str, list[Any]]:
        """Return the fields of `paths` (relative to `root`, or this template's own root) as columns.

        Args:
            paths: The files' paths or URLs.
            root: The default root (the glob's prefix, or the paths' common directory).

        Raises:
            ValueError: A path does not match, or a label is outside `classes`."""
        base = root if self.root is None else self.root
        values: dict[str, list[Any]] = {k: [] for k in self._kinds}
        bad: list[str] = []
        for p in paths:
            rel = p[len(base):].lstrip("/") if base and p.startswith(base) else p
            m = self._regex.fullmatch(rel)
            if m is None:
                bad.append(rel)
                continue
            for k, kind in self._kinds.items():
                v = m.group(k)
                values[k].append(int(v) if kind == "int" else float(v) if kind == "float" else v)
        if bad:
            where = f"below {base!r}" if base else "(whole paths)"
            raise ValueError(f"Template({self.pattern!r}): {len(bad)} of {len(paths)} paths {where} do not match, "
                             f"for example {bad[:3]}; pass root= if the paths are relative to another directory")
        if self.label is None:
            return values
        names = values.pop(self.label)
        order = list(self.classes) if self.classes is not None else sorted(set(names))
        code = {c: i for i, c in enumerate(order)}
        unknown = sorted(set(names) - set(code))
        if unknown:
            raise ValueError(f"Template({self.pattern!r}): classes {unknown[:5]} are not in classes= "
                             f"({len(order)} names)")
        return {"label": [code[c] for c in names], "class": names, **values}


def common_dir(paths: Sequence[str]) -> str:
    """The longest directory prefix (ending in `/`) shared by `paths`: the default root of a list of paths."""
    if not paths:
        return ""
    a, b = min(paths), max(paths)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n][: a[:n].rfind("/") + 1]


def glob_root(pattern: str) -> str:
    """The fixed prefix of a glob, up to its last `/` before the first wildcard: its default root."""
    cut = min((i for i, c in enumerate(pattern) if c in "*?["), default=len(pattern))
    return pattern[: pattern.rfind("/", 0, cut) + 1]


IMAGE_FOLDER = Template("{class}/**", label="class")
"""torchvision's `ImageFolder` layout: the class is the first directory below the root, at any depth below it."""

PARENT = Template("**/{class}/{_}", label="class", root="")
"""Each file's class is the directory it sits in, wherever that is."""
