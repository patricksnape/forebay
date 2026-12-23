"""What the subcommands share: how they are declared, and how their results are printed."""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import enum
import glob
import json
import math
import os
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn, TypeVar

from forebay._cli._spelling import spelled

if TYPE_CHECKING:
    from forebay.index import Indexed, Template

E = TypeVar("E", bound=enum.Enum)


#: The commands that a wrong name may mean: the other group's, by the group and the name given.
_ELSEWHERE = {
    ("index", "images"): "'forebay index files' takes images where they are, and 'forebay ingest "
    "images' copies them into a new dataset",
    ("index", "video"): "'forebay index files' takes videos where they are, and 'forebay ingest "
    "video' copies them into a new dataset",
    ("ingest", "files"): "'forebay index files' takes files where they are, and 'forebay ingest "
    "images' and 'video' copy them into a new dataset",
}


class Parser(argparse.ArgumentParser):
    """A parser whose errors show the usage of the command that has them, and what was meant."""

    #: The names of the commands, by the group they are in ("" for the top).
    groups: ClassVar[dict[str, list[str]]] = {}

    def parse_known_args(self, args: Any = None, namespace: Any = None) -> tuple[Any, list[str]]:
        """Parse, and refuse here what no argument takes."""
        found, extra = super().parse_known_args(args, namespace)
        if extra:
            self.error(f"unrecognized arguments: {' '.join(extra)}{self._meant(extra)}")
        return found, extra

    def _meant(self, extra: list[str]) -> str:
        options = [o for o in self._option_string_actions if o.startswith("--")]
        for given in extra:
            if given.startswith("--"):
                name = given.partition("=")[0].replace("_", "-")
                if close := difflib.get_close_matches(name, options, 1):
                    return f" (did you mean {close[0]}?)"
        return ""

    def error(self, message: str) -> NoReturn:
        """Print the usage and `message`, and exit with 2."""
        if m := re.search(r"invalid choice: '([^']*)'", message):
            message += self._command(m[1])
        super().error(message)

    def _command(self, name: str) -> str:
        """What the wrong command `name` may mean, to add to the message."""
        group = self.prog.partition(" ")[2]
        if text := _ELSEWHERE.get((group, name)):
            return f". {text}"
        found = [f"forebay {g} {name}" for g, names in self.groups.items() if g and name in names]
        if not found:
            close = difflib.get_close_matches(name, self.groups.get(group, ()), 1)
            found = [f"{self.prog} {c}" for c in close]
        return f". Did you mean '{found[0]}'?" if found else ""


def traceback_option(p: argparse.ArgumentParser, default: bool | str) -> None:
    """`--traceback`, which every command takes, before its name or after it."""
    p.add_argument(
        "--traceback",
        action="store_true",
        default=default,
        help="on an error, show the Python traceback",
    )


class Command:
    """A parser that subcommands are added to. Without one, it prints its help."""

    def __init__(self, parser: argparse.ArgumentParser, name: str = "") -> None:
        parser.set_defaults(run=lambda _: parser.print_help())
        self._sub = parser.add_subparsers(title="commands", metavar="COMMAND", parser_class=Parser)
        self._names: list[str] = []
        Parser.groups[name] = self._names

    def group(self, name: str, help: str, description: str) -> Command:
        """Add a command that has subcommands of its own."""
        self._names.append(name)
        p = self._sub.add_parser(name, help=help, description=description, allow_abbrev=False)
        traceback_option(p, argparse.SUPPRESS)
        return Command(p, name)

    def leaf(
        self,
        name: str,
        run: Callable[[argparse.Namespace], None],
        help: str,
        description: str = "",
        python: str = "",
    ) -> Leaf:
        """Add a command that calls `run`, and return it to declare its arguments."""
        self._names.append(name)
        p = self._sub.add_parser(
            name,
            help=help,
            description=description or help[0].upper() + help[1:] + ".",
            epilog=f"In Python: {python}" if python else None,
            allow_abbrev=False,
        )
        traceback_option(p, argparse.SUPPRESS)

        leaf = Leaf(p)

        def call(args: argparse.Namespace) -> None:
            args.usage_error = p.error
            run(args)

        p.set_defaults(run=call, spelled=leaf.spelled)
        return leaf


class Leaf:
    """A command's arguments, named as the parameters of the Python function it calls."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        self._parser = parser
        self._positional: list[str] = []
        self._places: list[str] = []
        self._options: list[str] = []

    def positional(self, name: str, help: str, many: bool = False) -> Leaf:
        """Add an argument given by its place, or with `many` one or more of them."""
        self._places.append(name)
        metavar = name.upper()
        self._parser.add_argument(name, metavar=metavar, help=help, nargs="+" if many else None)
        self._positional.append(f"{metavar} [{metavar} ...]" if many else metavar)
        # The options come last: one that takes several values would take the places' too.
        self._parser.usage = " ".join(["%(prog)s", *self._positional, "[OPTIONS]"])
        return self

    def option(self, name: str, help: str, **kwargs: Any) -> Leaf:
        """Add `--name`, spelled with dashes, for the parameter `name`."""
        self._options.append(name)
        if kwargs.get("default") is not None and kwargs.get("action") is None:
            help += " (default: %(default)s)"
        self._parser.add_argument("--" + name.replace("_", "-"), dest=name, help=help, **kwargs)
        return self

    def flag(self, name: str, help: str) -> Leaf:
        """Add `--name`, which is off without it."""
        return self.option(name, help, action="store_true")

    def several(self, name: str, metavar: str, help: str, **kwargs: Any) -> Leaf:
        """Add `--name`, which takes one or more values."""
        return self.option(name, help, nargs="+", action="extend", metavar=metavar, **kwargs)

    def spelled(self, text: str) -> str:
        """A message of the Python function, with its parameters as this command's arguments."""
        return spelled(text, self._options, self._places)

    def json(self) -> Leaf:
        """Add `--json`."""
        return self.flag("json", "print the result as JSON, and nothing else")

    def endpoint(self) -> Leaf:
        """Add `--endpoint`."""
        return self.option("endpoint", "the URL of an S3-compatible service", metavar="URL")

    def root_dir(self) -> Leaf:
        """Add `--root-dir`."""
        return self.option(
            "root_dir", "where relative paths start (default: the working directory)", metavar="DIR"
        )


def member(members: type[E]) -> Callable[[str], E]:
    """The type of an option that takes a member of an enum by its value."""

    def parse(text: str) -> E:
        for m in members:
            if m.value == text:
                return m
        raise argparse.ArgumentTypeError(
            f"{text!r} is not one of {', '.join(str(m.value) for m in members)}"
        )

    return parse


def paths(given: list[str], listing: tuple[str, ...] = ()) -> str | list[str]:
    """Paths for a function that takes a pattern, or a list.

    One argument is a file, as a pattern that the shell expanded may match only one, unless it has
    wildcards or is a file of paths, by its extension in `listing`."""
    one = given[0]
    if len(given) > 1 or os.path.exists(one) and not one.endswith(listing):
        return given
    return one if glob.has_magic(one) or one.endswith(listing) else given


def template(args: argparse.Namespace) -> Template | None:
    """`--fields-from-path` and the options beside it as the template they describe."""
    from forebay.index import IMAGE_FOLDER, PARENT, Template

    pattern: str | None = args.fields_from_path
    presets = {"image-folder": IMAGE_FOLDER, "parent": PARENT}
    if args.label is not None and (pattern is None or pattern in presets):
        args.usage_error("--label names a field of a pattern given as --fields-from-path")
    if pattern is None:
        if args.relative_to_dir is not None:
            args.usage_error("--relative-to-dir is where the paths of --fields-from-path start")
        if args.classes is not None:
            args.usage_error("--classes are the names of the --label field of --fields-from-path")
        return None
    if pattern not in presets and "{" not in pattern:
        close = difflib.get_close_matches(pattern.replace("_", "-").lower(), presets, 1)
        args.usage_error(
            f"--fields-from-path: {pattern!r} is not a pattern with a {{field}}, nor one of "
            f"{', '.join(presets)}" + (f" (did you mean {close[0]}?)" if close else "")
        )
    made = presets.get(pattern) or Template(pattern, label=args.label)
    if args.classes is not None:
        if made.label is None:
            args.usage_error("--classes are the names of the pattern's --label field: name it")
        made = dataclasses.replace(made, classes=args.classes)
    if args.relative_to_dir is None:
        return made
    return dataclasses.replace(made, relative_to_dir=args.relative_to_dir)


def classes_option(leaf: Leaf) -> Leaf:
    """Add `--classes`."""
    return leaf.several(
        "classes",
        "NAME",
        "the class names in label order, for the labels of another dataset (default: the names "
        "there are, sorted)",
    )


def template_options(leaf: Leaf) -> Leaf:
    """Add `--fields-from-path`, `--label`, `--classes` and `--relative-to-dir`."""
    return classes_option(
        leaf.option(
            "fields_from_path",
            "read columns from each path: a pattern such as '{class}/{session}/**', image-folder "
            "(the first directory is the class) or parent (the last one is)",
            metavar="PATTERN",
        ).option("label", "the field of the pattern that is the label", metavar="FIELD")
    ).option(
        "relative_to_dir",
        "where the pattern starts (default: the glob's fixed part, or the paths' common directory)",
        metavar="DIR",
    )


def print_json(value: object) -> None:
    """Print `value` as JSON. Numbers that JSON lacks, such as infinity, are null."""
    print(json.dumps(_finite(value), indent=1, default=str))


def _finite(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    return [_finite(v) for v in value] if isinstance(value, (list, tuple)) else value


def print_indexed(args: argparse.Namespace, indexed: Indexed) -> None:
    """Print what a dataset function returned."""
    if args.json:
        print_json(
            {
                "dataset_dir": indexed.dataset.dataset_dir,
                "rows": indexed.rows,
                "columns": indexed.columns,
                "manifest_path": indexed.manifest_path,
                "replaced": indexed.replaced,
            }
        )
        return
    print(f"dataset:  {indexed.dataset.dataset_dir}")
    print(f"rows:     {indexed.rows}")
    print(f"columns:  {', '.join(indexed.columns)}")
    print(f"manifest: {indexed.manifest_path}")
    if indexed.replaced is not None:
        print(f"replaced: {indexed.replaced}")
