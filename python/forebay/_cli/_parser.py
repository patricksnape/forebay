"""What the subcommands share: how they are declared, and how their results are printed."""

from __future__ import annotations

import argparse
import enum
import glob
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from forebay.index import Indexed, Template

E = TypeVar("E", bound=enum.Enum)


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

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        parser.set_defaults(run=lambda _: parser.print_help())
        self._sub = parser.add_subparsers(title="commands", metavar="COMMAND")

    def group(self, name: str, help: str, description: str) -> Command:
        """Add a command that has subcommands of its own."""
        p = self._sub.add_parser(name, help=help, description=description, allow_abbrev=False)
        traceback_option(p, argparse.SUPPRESS)
        return Command(p)

    def leaf(
        self,
        name: str,
        run: Callable[[argparse.Namespace], None],
        help: str,
        description: str = "",
        python: str = "",
    ) -> Leaf:
        """Add a command that calls `run`, and return it to declare its arguments."""
        p = self._sub.add_parser(
            name,
            help=help,
            description=description or help[0].upper() + help[1:] + ".",
            epilog=f"In Python: {python}" if python else None,
            allow_abbrev=False,
        )
        traceback_option(p, argparse.SUPPRESS)

        def call(args: argparse.Namespace) -> None:
            args.usage_error = p.error
            run(args)

        p.set_defaults(run=call)
        return Leaf(p)


class Leaf:
    """A command's arguments, named as the parameters of the Python function it calls."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        self._parser = parser
        self._positional: list[str] = []

    def positional(self, name: str, help: str, many: bool = False) -> Leaf:
        """Add an argument given by its place, or with `many` one or more of them."""
        metavar = name.upper()
        self._parser.add_argument(name, metavar=metavar, help=help, nargs="+" if many else None)
        self._positional.append(f"{metavar} [{metavar} ...]" if many else metavar)
        # The options come last: one that takes several values would take the places' too.
        self._parser.usage = " ".join(["%(prog)s", *self._positional, "[OPTIONS]"])
        return self

    def option(self, name: str, help: str, **kwargs: Any) -> Leaf:
        """Add `--name`, spelled with dashes, for the parameter `name`."""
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
    """`--fields-from-path` and `--label` as the template they describe."""
    from forebay.index import IMAGE_FOLDER, PARENT, Template

    pattern: str | None = args.fields_from_path
    presets = {"image-folder": IMAGE_FOLDER, "parent": PARENT}
    if args.label is not None and (pattern is None or pattern in presets):
        args.usage_error("--label names a field of a pattern given as --fields-from-path")
    if pattern is None:
        return None
    return presets.get(pattern) or Template(pattern, label=args.label)


def template_options(leaf: Leaf) -> Leaf:
    """Add `--fields-from-path` and `--label`."""
    return leaf.option(
        "fields_from_path",
        "read columns from each path: a pattern such as '{class}/{session}/**', image-folder "
        "(the first directory is the class) or parent (the last one is)",
        metavar="PATTERN",
    ).option("label", "the field of the pattern that is the label", metavar="FIELD")


def print_indexed(indexed: Indexed) -> None:
    """Print what a dataset function returned."""
    print(f"dataset:  {indexed.dataset.dataset_dir}")
    print(f"rows:     {indexed.rows}")
    print(f"columns:  {', '.join(indexed.columns)}")
    print(f"manifest: {indexed.manifest_path}")
