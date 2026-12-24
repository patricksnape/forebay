"""Path templates: fields read from where a file sits (`forebay.index.Template`)."""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any

from forebay._inputs import class_list
from forebay._paths import path_str

_TOKEN = re.compile(r"\*\*/|\*\*|\{([^{}]*)\}")
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass(frozen=True)
class Template:
    """How to read a file's fields from its path, such as its class and session.

    The pattern is matched against each file's path below `relative_to_dir`. Each named field
    becomes a column of the row, so the plan can filter, weight and group by it
    (`Plan(where="session == 's1'")`, `Balance("session")`).

    | in the pattern | matches |
    |---|---|
    | `{name}` | one path segment, or part of one (`frame_{n}.jpg`): a string column |
    | `{name:d}`, `{name:f}` | an integer or a number: an integer or float column |
    | `{name:**}` | several segments: a string column |
    | `{_}` | one segment, not kept |
    | `**/`, a final `**` | any number of directories, or the rest of the path |
    | anything else | itself |

    `forebay.index.IMAGE_FOLDER` and `forebay.index.PARENT` are the common layouts. Every path must
    match: one that does not raises an error naming it.

    Args:
        pattern: The pattern, for example `"{class}/{session}/{frame:d}.jpg"`.
        label: A field to turn into labels: the row's `label` is its code and `class` its name, as
            torchvision's `ImageFolder` gives them. Codes follow `classes`, else the sorted names.
        classes: The class names in code order, for example another split's
            (`forebay.Dataset(train).classes`), so a validation split's codes match training's. A
            name outside them raises an error. `None` sorts the names. With a glob, a class folder
            directly below its fixed part counts too when no file in it matches.
        relative_to_dir: The directory paths are matched relative to. `None` uses the glob's fixed
            prefix, or the common directory of a list of paths. `""`: the whole path.
    """

    pattern: str
    _: KW_ONLY
    label: str | None = None
    classes: Sequence[str] | None = None
    relative_to_dir: str | os.PathLike[str] | None = None
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)
    _kinds: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        out, kinds, at = [], {}, 0
        for m in _TOKEN.finditer(self.pattern):
            out.append(re.escape(self.pattern[at : m.start()]))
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
                raise ValueError(
                    f"Template({self.pattern!r}): field {name!r} is not a name, or is named twice"
                )
            if spec not in ("", "d", "f", "**"):
                raise ValueError(
                    f"Template({self.pattern!r}): {{{name}:{spec}}}: the format is :d, :f or :**"
                )
            kinds[name] = {"": "str", "**": "str", "d": "int", "f": "float"}[spec]
            body = {"": "[^/]+?", "**": ".+?", "d": r"[-+]?\d+", "f": _FLOAT}[spec]
            out.append(f"(?P<{name}>{body})")
        out.append(re.escape(self.pattern[at:]))
        if self.label is not None and self.label not in kinds:
            raise ValueError(
                f"Template({self.pattern!r}): label {self.label!r} is not one of its fields "
                f"{list(kinds)}"
            )
        reserved = {"label", "class"} if self.label is not None else set()
        clash = reserved & (set(kinds) - {self.label})
        if clash:
            raise ValueError(
                f"Template({self.pattern!r}): {sorted(clash)} name the label columns; "
                "rename the field"
            )
        object.__setattr__(self, "_regex", re.compile("".join(out)))
        object.__setattr__(self, "_kinds", kinds)

    def columns_named(self) -> list[str]:
        """Return the names of the columns this template adds.

        Its label field adds `label` and `class`."""
        named = [k for k in self._kinds if k != self.label]
        return (["label", "class"] if self.label is not None else []) + named

    def columns(
        self,
        paths: Sequence[str],
        relative_to_dir: str,
        keys: bool = False,
        folders: Sequence[str] = (),
    ) -> tuple[dict[str, list[Any]], dict[str, list[str] | None]]:
        """Return the fields of `paths` as columns, and which columns are categories.

        The paths are relative to `relative_to_dir`, or to this template's own. The categories are
        the string columns, however many distinct values they have, and `class` for the label field,
        with its names in label order.

        Args:
            paths: The files' paths or URLs (local paths are taken absolute, as `canonical` gives
                them).
            relative_to_dir: The default directory (the glob's prefix, or the paths' common
                directory).
            keys: The paths are keys inside shards, not files: the directory is taken as written,
                not made absolute.
            folders: The class folders there are, with files or without (`class_folders`).

        Raises:
            ValueError: A path does not match, or a label is outside `classes`."""
        base = relative_to_dir if self.relative_to_dir is None else path_str(self.relative_to_dir)
        # (a directory: "" matches whole paths; a root matches the paths in it, by whole components)
        base = (base if keys else canonical(base)).rstrip("/") + "/" if base else ""
        values: dict[str, list[Any]] = {k: [] for k in self._kinds}
        bad: list[str] = []
        outside: list[str] = []
        for p in paths if keys else [canonical(q) for q in paths]:
            if base and not p.startswith(base):
                outside.append(p)
                continue
            rel = p[len(base) :]
            m = self._regex.fullmatch(rel)
            if m is None:
                bad.append(rel)
                continue
            for k, kind in self._kinds.items():
                v = m.group(k)
                values[k].append(int(v) if kind == "int" else float(v) if kind == "float" else v)
        if outside:
            raise ValueError(
                f"Template({self.pattern!r}): {len(outside)} of {len(paths)} paths are not in "
                f"{base!r}, for example {outside[:3]}; pass the directory they are in as "
                "relative_to_dir="
            )
        if bad:
            where = f"below {base!r}" if base else "(whole paths)"
            raise ValueError(
                f"Template({self.pattern!r}): {len(bad)} of {len(paths)} paths {where} do not "
                f"match, for example {bad[:3]}; pass relative_to_dir= if the paths are relative "
                "to another directory"
            )
        cats: dict[str, list[str] | None] = {
            k: None for k, kind in self._kinds.items() if kind == "str" and k != self.label
        }
        if self.label is None:
            return values, cats
        names = values.pop(self.label)
        order = class_list(f"Template({self.pattern!r})", names, folders, self.classes)
        code = {c: i for i, c in enumerate(order)}
        return {"label": [code[c] for c in names], "class": names, **values}, {
            "class": order,
            **cats,
        }

    def class_folders(self, root: str, below: str) -> list[str]:
        """Return the local class folders that a glob covers, when they are the first directories.

        Args:
            root: The glob's fixed prefix.
            below: The rest of the glob."""
        own = self.relative_to_dir
        if (
            self.label is None
            or not self.pattern.startswith(f"{{{self.label}}}/")
            or "://" in root
            or (own is not None and canonical(path_str(own)).rstrip("/") != root.rstrip("/"))
        ):
            return []
        first = below.partition("/")[0]
        return [
            d.name
            for d in os.scandir(root)
            if d.is_dir()
            and not d.name.startswith((".", "_forebay"))
            and (first == "**" or fnmatch.fnmatch(d.name, first))
        ]


def canonical(p: str) -> str:
    """A path as templates match it: a URL as it is, a local path absolute with `/` separators."""
    if "://" in p:
        return p
    return os.path.abspath(p).replace(os.sep, "/")


def common_dir(paths: Sequence[str]) -> str:
    """The longest directory prefix (ending in `/`) of `paths`: a list of paths' default root."""
    if not paths:
        return ""
    a, b = min(paths), max(paths)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n][: a[:n].rfind("/") + 1]


def glob_root(pattern: str) -> str:
    """A glob's fixed prefix, up to its last `/` before the first wildcard: its default root."""
    cut = min((i for i, c in enumerate(pattern) if c in "*?["), default=len(pattern))
    return pattern[: pattern.rfind("/", 0, cut) + 1]


IMAGE_FOLDER = Template("{class}/**", label="class")
"""torchvision's `ImageFolder` layout: the class is the first directory below the root.

Files may sit at any depth below the class directory."""

PARENT = Template("**/{class}/{_}", label="class", relative_to_dir="")
"""Each file's class is the directory it sits in, wherever that is."""
