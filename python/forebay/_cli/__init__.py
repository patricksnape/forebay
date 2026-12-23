"""The `forebay` command, which `python -m forebay` runs too.

Each subcommand parses its arguments, calls the Python function that does the work and prints the
result. No library module imports this package.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import threading
import warnings
from collections.abc import Callable, Generator, Sequence
from typing import TextIO

from forebay._cli import _index, _ingest, _kernels, _machine, _report
from forebay._cli._parser import Command, Parser, traceback_option

_DESCRIPTION = "Data loading for GPU training: make datasets, and look at this install."


#: The packages whose modules have other names.
_PACKAGES = {"lance": "pylance", "PIL": "pillow", "nvidia": "nvidia-libnvcomp"}


def parser() -> argparse.ArgumentParser:
    """The parser of every subcommand."""
    from forebay import __version__

    top = Parser(
        prog="forebay",
        description=_DESCRIPTION,
        epilog="'forebay COMMAND --help' describes a command. The Python function each one calls: "
        "https://forebay.readthedocs.io/en/latest/reference/cli/",
        allow_abbrev=False,
    )
    top.add_argument("--version", action="version", version=f"forebay {__version__}")
    traceback_option(top, default=False)
    commands = Command(top)
    for module in (_machine, _index, _ingest, _report, _kernels):
        module.add(commands)
    return top


def _line(text: str) -> str:
    """`text` on one line."""
    return " ".join(text.split())


@contextlib.contextmanager
def _terminable() -> Generator[None]:
    """End on SIGTERM as on an error, so that what a command was writing is deleted."""

    def end(number: int, frame: object) -> None:
        raise SystemExit(128 + number)

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.signal(signal.SIGTERM, end)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before if before is not None else signal.SIG_DFL)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Args:
        argv: The arguments. `None` takes the process's.

    Returns:
        The exit code: 0, or 1 when the command failed. Arguments that do not parse exit with 2."""
    args = parser().parse_args(argv)
    # Only the help has no arguments to spell.
    spelled: Callable[[str], str] = getattr(args, "spelled", str)

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        print(f"forebay: warning: {spelled(_line(str(message)))}", file=sys.stderr)

    try:
        with warnings.catch_warnings(), _terminable():
            warnings.showwarning = show  # ty: ignore[invalid-assignment]
            args.run(args)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader of the output, such as `head`, has what it wanted.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except KeyboardInterrupt:
        if args.traceback:
            raise
        print("forebay: interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        if args.traceback:
            raise
        text = spelled(_line(str(e)))
        if isinstance(e, ModuleNotFoundError) and e.name and "pip install" not in text:
            package = e.name.partition(".")[0]
            text += f": pip install {_PACKAGES.get(package, package)}"
        # These say what is wrong with the input. Of any other, the type says more than the text.
        if not text or not isinstance(e, (ValueError, TypeError, OSError, ImportError)):
            text = f"{type(e).__name__}: {text}".rstrip(": ")
        print(f"forebay: error: {text} (--traceback shows where)", file=sys.stderr)
        return 1
    return 0
