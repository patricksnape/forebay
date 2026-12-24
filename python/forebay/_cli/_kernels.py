"""`forebay kernels`: GPU kernels compiled ahead of time."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

from forebay._cli._parser import Command, print_json

if TYPE_CHECKING:
    from forebay.kernel import Kernel


def _bundle(a: argparse.Namespace) -> None:
    from forebay import kernels

    # A module of the user's is looked up in the working directory too, as `python -m` does.
    sys.path.insert(0, os.getcwd())
    found: list[Kernel] = []
    for ref in a.kernels or ():
        module, _, name = ref.partition(":")
        if not name:
            a.usage_error(f"--kernels: {ref!r} is not MODULE:NAME")
        value = getattr(importlib.import_module(module), name, None)
        if value is None:
            raise ValueError(f"--kernels: the module {module} has no {name}")
        found.extend(value if isinstance(value, (list, tuple)) else [value])
    if not found and not a.builtins:
        a.usage_error("nothing to compile: give --kernels, --builtins or both")
    done = kernels.bundle(a.bundle_dir, found, a.archs, builtins=a.builtins, ptx=a.ptx)
    _print(a, [f"{name}, sm_{arch}" for name, arch in done], a.bundle_dir)


def _compile(a: argparse.Namespace) -> None:
    from forebay.kernels import aot

    if a.baseline and a.arch is not None:
        a.usage_error("--baseline is for one architecture: leave out --arch")
    names = aot.compile_builtins(a.out_dir, a.arch, baseline=a.baseline)
    _print(a, names, a.out_dir)


def _print(a: argparse.Namespace, names: Sequence[str], where: str) -> None:
    if a.json:
        print_json({"dir": os.path.abspath(where), "kernels": names})
    else:
        print(f"{len(names)} kernels written to {where}")


def add(commands: Command) -> None:
    """Add `forebay kernels`."""
    g = commands.group(
        "kernels",
        "compile GPU kernels ahead of time",
        "Compile GPU kernels ahead of time, for machines without a compiler. Needs Triton.",
    )
    p = g.leaf(
        "bundle",
        _bundle,
        "a directory of compiled kernels to ship with your code",
        "Compile kernels into a directory that forebay.kernels.cache(BUNDLE_DIR, compile=False) "
        "loads.",
        python="forebay.kernels.bundle",
    )
    p.positional("bundle_dir", "where to write the kernels")
    p.several("kernels", "MODULE:NAME", "a forebay.kernel.Kernel, or a list of them, in a module")
    p.flag("builtins", "compile forebay's own kernels too")
    p.several("archs", "ARCH", "the GPUs to compile for, as 10 x the compute capability, such as "
              "80 90 (default: this GPU)", type=int)  # fmt: skip
    p.flag("ptx", "write portable PTX, which any newer GPU's driver compiles").json()
    p = g.leaf(
        "compile",
        _compile,
        "forebay's own kernels, for a build of forebay from source",
    )
    p.positional("out_dir", "where to write the kernels")
    p.option("arch", "the GPU to compile for, as 10 x the compute capability (default: this GPU)",
             type=int)  # fmt: skip
    p.flag("baseline", "write the PTX for the oldest supported GPU, which a wheel holds").json()
