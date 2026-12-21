"""Compile forebay's Triton kernels ahead of time for Rust's launcher (forebay-gpu's triton module).

Outputs cubin / PTX plus the launch metadata (name, num_warps, shared memory, the parameter count
including Triton's scratch pointers, the source's sha256).

    python -m forebay.kernels.aot OUT_DIR [ARCH]   # NAME.cubin / .ptx / .json for this GPU (or ARCH)
    python -m forebay.kernels.aot --baseline DIR   # the sm_75 PTX + metadata release builds embed
                                                   # (FOREBAY_TRITON_BASELINE=DIR; tools/build_wheel.sh)
    python -m forebay.kernels.aot bundle DIR [--ptx | --arch 80 --arch 90] --kernels pkg.mod:KERNELS [--builtins]
                                                   # a kernel cache to ship (forebay.kernels.cache(
                                                   # DIR, compile=False))
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from forebay.kernel import Compiled

if TYPE_CHECKING:
    from forebay.kernel import Kernel

#: kernel (variant) name -> (module, function, Triton signature, constexprs, num_warps), built from
#: the kernels' forebay.Kernel declarations (forebay.kernels.signatures for the Rust-launched ones,
#: the stage modules for the declared stages): no hand-written signatures.
KERNELS: dict[str, tuple[str, str, dict[str, str], dict[str, object], int]] = {}


#: The prebuilt PTX target: the oldest GPU generation forebay supports (Turing); the driver compiles
#: it for newer GPUs.
BASELINE_ARCH = 75


def _declared() -> dict[str, tuple[Kernel, dict[str, str]]]:
    """Every built-in kernel, declared as forebay.Kernel (the user kernel interface).

    {variant name: (Kernel, dtypes)}."""
    from forebay.heatmap import declarations as heatmap
    from forebay.kernels.signatures import declarations as rust
    from forebay.mixup import declarations as mixup
    from forebay.mosaic import declarations as mosaic
    from forebay.pixels import declarations as pixels

    out: dict[str, tuple[Kernel, dict[str, str]]] = {}
    for k in rust() + heatmap() + mixup() + mosaic() + pixels():
        for d in k.variant_dtypes():
            out[k.variant(d)] = (k, d)
    return out


DECLARED = _declared()
for _name, (_k, _d) in DECLARED.items():
    assert isinstance(_k.fn, str)  # (built-ins are declared as "module:name")
    _mod, _fn = _k.fn.split(":")
    KERNELS[_name] = (_mod, _fn, _k.signature(_d), dict(_k.constexprs), _k.num_warps)


def source_sha256(name: str) -> str:
    """sha256 of the kernel's source file (found without importing it: no Triton needed)."""
    import hashlib
    import importlib.util

    spec = importlib.util.find_spec(KERNELS[name][0])
    assert spec is not None and spec.origin is not None
    return hashlib.sha256(pathlib.Path(spec.origin).read_bytes()).hexdigest()


def kernel_key(
    fn_name: str,
    sig: Mapping[str, str],
    consts: Mapping[str, object],
    warps: int,
    arch: int,
    sha: str,
) -> str:
    """The cache key of a compiled kernel.

    Everything that determines the binary, computable
    without Triton (so a cluster node finds its kernels without a compiler)."""
    import hashlib

    return hashlib.sha256(
        json.dumps(
            [
                fn_name,
                list(sig.items()),
                sorted(consts.items(), key=lambda kv: kv[0]),
                warps,
                arch,
                sha,
            ]
        ).encode()
    ).hexdigest()[:32]


def _compatible(arch: int) -> range:
    """Architectures whose cubins run on `arch`: itself, then lower minors of its major."""
    return range(arch, arch // 10 * 10 - 1, -1)


#: The oldest architecture forebay's kernels target (PTX of it runs on every newer GPU).
OLDEST_ARCH = 75


def _load(key: str) -> Compiled | None:
    """A cache entry: its metadata with "cubin" (bytes, or None in a PTX-only entry) and "ptx"."""
    from forebay.kernels import search_dirs

    for d in search_dirs():
        base = os.path.join(d, key)
        if os.path.exists(base + ".json"):
            meta: Compiled = json.loads(pathlib.Path(base + ".json").read_text())
            cubin = pathlib.Path(base + ".cubin")
            meta["cubin"] = cubin.read_bytes() if cubin.exists() else None
            ptx = pathlib.Path(base + ".ptx")
            meta["ptx"] = ptx.read_text() if ptx.exists() else ""
            return meta
    return None


def _store(d: str, key: str, meta: Mapping[str, object], cubin: bytes | None, ptx: str) -> None:
    """Write an entry (cubin None: PTX only)."""
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, key)
    exts = (".ptx", ".json") if cubin is None else (".cubin", ".ptx", ".json")
    if cubin is not None:
        pathlib.Path(base + ".cubin.tmp").write_bytes(cubin)
    pathlib.Path(base + ".ptx.tmp").write_text(ptx)
    pathlib.Path(base + ".json.tmp").write_text(json.dumps(meta))
    for ext in exts:  # (the json last: it marks the entry complete)
        os.replace(base + ext + ".tmp", base + ext)


def _triton_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("triton") is not None


_PTX_WARNED: set[tuple[str, int]] = set()


def compile_fn(
    get_fn: Callable[[], object],
    fn_name: str,
    sig: dict[str, str],
    consts: Mapping[str, object],
    warps: int,
    arch: int,
    sha: str,
    label: str,
    into: str | None = None,
    ptx_only: bool = False,
) -> Compiled:
    """The kernel for `arch`, in this order.

    A cached cubin (forebay.kernels.search_dirs; a lower
    minor of the same major serves too); compiled by Triton when compiling is on and Triton is
    installed (get_fn() gives the @triton.jit function; only then is Triton needed), stored in the
    cache dir; else the cached PTX of an older architecture, compiled by the driver (slower code; a
    warning). Returns the launch metadata Rust's launcher reads (name, arch, num_warps, shared,
    params incl. Triton's scratch pointers, user_params, block, source_sha256) + "cubin" (the
    image to load: a cubin, or NUL-terminated PTX) + "ptx" + "source" ("cached" / "compiled" /
    "ptx"). With `into` (bundling), the entry for `arch` is written there (PTX only with
    ptx_only), copied from a cache when one holds it."""
    import warnings

    from forebay.kernels import KernelNotCached, cache_dir, compiling, search_dirs

    if into is None:
        for a in _compatible(arch):
            hit = _load(kernel_key(fn_name, sig, consts, warps, a, sha))
            if hit is not None and hit["cubin"] is not None:
                return dict(hit, source="cached")
        if not (compiling() and _triton_available()):
            for a in range(arch, OLDEST_ARCH - 1, -1):  # (PTX of any older architecture)
                hit = _load(kernel_key(fn_name, sig, consts, warps, a, sha))
                if hit is not None and hit["ptx"]:
                    if (label, arch) not in _PTX_WARNED:
                        _PTX_WARNED.add((label, arch))
                        warnings.warn(
                            f"forebay: GPU kernel {label} runs from cached PTX for sm_{a}, compiled by the "
                            f"driver for sm_{arch} (may be slower than a cubin for this GPU)",
                            RuntimeWarning,
                            stacklevel=3,
                        )
                    return dict(hit, cubin=hit["ptx"].encode() + b"\0", source="ptx")
            if not compiling():
                raise KernelNotCached(
                    f"forebay: GPU kernel {label} for sm_{arch} is not in the kernel cache ({search_dirs() or 'none'}; "
                    f"key {kernel_key(fn_name, sig, consts, warps, arch, sha)}) and compiling is off. Build it with "
                    f"forebay.kernels.bundle(DIR, [your kernels], archs=({arch},)) (or ptx=True for one portable "
                    f"bundle) and pass DIR to forebay.kernels.cache(DIR, compile=False)."
                )
    else:  # (bundling: a kernel already in a cache is copied, not recompiled)
        key = kernel_key(fn_name, sig, consts, warps, arch, sha)
        hit = _load(key)
        if hit is not None and (hit["cubin"] is not None or ptx_only):
            cubin, ptx = hit.pop("cubin"), hit.pop("ptx")
            _store(into, key, hit, None if ptx_only else cubin, ptx)
            return dict(hit, cubin=cubin, ptx=ptx, source="cached")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    f = get_fn()
    order = getattr(f, "arg_names", None)
    csig = {p: sig[p] for p in order} if order is not None and set(order) == set(sig) else sig
    k = triton.compile(
        ASTSource(fn=f, signature=csig, constexprs=consts),
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": warps},
    )
    md = k.metadata
    m = re.search(r"\.entry\s+\w+\((.*?)\)", k.asm["ptx"], re.S)
    assert m is not None
    entry = m.group(1)
    # ("block": the kernel's BLOCK constexpr; launchers derive grids from it.)
    meta = {
        "name": md.name,
        "arch": arch,
        "num_warps": md.num_warps,
        "shared": md.shared,
        "params": len(entry.split(",")),
        "user_params": sum(1 for t in sig.values() if t != "constexpr"),
        "block": consts.get("BLOCK"),
        "source_sha256": sha,
        "label": label,
        "triton": triton.__version__,
    }
    d = into or cache_dir()
    if d:
        try:
            _store(
                d,
                kernel_key(fn_name, sig, consts, warps, arch, sha),
                meta,
                None if (into and ptx_only) else k.asm["cubin"],
                k.asm["ptx"],
            )
        except OSError:
            if into:
                raise
            # (an unwritable cache only costs the compile next time)
    return dict(meta, cubin=k.asm["cubin"], ptx=k.asm["ptx"], source="compiled")


def compile_kernel(
    name: str, arch: int | None = None, into: str | None = None, ptx_only: bool = False
) -> Compiled:
    """Built-in kernel `name` for `arch` (default: this GPU), cached or compiled."""
    import importlib

    mod, fn, sig, consts, warps = KERNELS[name]
    if arch is None:
        import triton

        arch = triton.runtime.driver.active.get_current_target().arch
    return compile_fn(
        lambda: getattr(importlib.import_module(mod), fn),
        fn,
        sig,
        consts,
        warps,
        int(arch),
        source_sha256(name),
        name,
        into,
        ptx_only,
    )


def bundle(
    bundle_dir: str,
    kernels: Kernel | Iterable[Kernel] = (),
    archs: Iterable[int] | None = None,
    builtins: bool = False,
    ptx: bool = False,
) -> list[tuple[str, int]]:
    """Build a kernel directory offline for forebay.kernels.cache(bundle_dir, compile=False).

    `kernels`
    (forebay.Kernel declarations with `variants`) and, with builtins=True, forebay's own (they
    also ship as PTX in the wheel), for each of `archs` (10 x compute capability). ptx=True: PTX
    only, by default for the oldest architecture (sm_75): one portable bundle the driver compiles
    for any newer GPU (slower code than native cubins); else cubins for `archs` (default: this
    GPU), a cubin for sm_80 also serving sm_86 / sm_89. Needs Triton, not a GPU of those
    architectures. Returns [(name, arch)]; writes bundle_dir/bundle.json listing them."""
    import triton

    from forebay.kernel import Kernel

    if archs is None:
        archs = (OLDEST_ARCH,) if ptx else (triton.runtime.driver.active.get_current_target().arch,)
    ks: list[Kernel] = [kernels] if isinstance(kernels, Kernel) else list(kernels)
    for k in ks:
        if not k.variants:
            raise ValueError(
                f"bundle: kernel {k.fn_name()} declares no variants (Kernel(..., variants=({{column: forebay.DType...}}, "
                f"...)): the dtypes to prebuild)"
            )
    done: list[tuple[str, int]] = []
    for a in archs:
        if builtins:
            for name in KERNELS:
                compile_kernel(name, int(a), into=bundle_dir, ptx_only=ptx)
                done.append((name, int(a)))
        for k in ks:
            for d in k.variant_dtypes():
                k.compile(d, int(a), bundle_dir=bundle_dir, ptx_only=ptx)
                done.append((k.variant(d), int(a)))
    pathlib.Path(bundle_dir, "bundle.json").write_text(
        json.dumps(
            {
                "triton": triton.__version__,
                "format": "ptx" if ptx else "cubin",
                "kernels": [{"name": n, "arch": a} for n, a in done],
            },
            indent=1,
        )
    )
    return done


def _bundle_cli(argv: Sequence[str]) -> None:
    import argparse
    import importlib

    ap = argparse.ArgumentParser(
        prog="python -m forebay.kernels.aot bundle", description=bundle.__doc__
    )
    ap.add_argument("bundle_dir")
    ap.add_argument(
        "--arch",
        type=int,
        action="append",
        help="10 x compute capability (repeatable); default: this GPU",
    )
    ap.add_argument(
        "--kernels",
        action="append",
        default=[],
        metavar="MODULE:ATTR",
        help="a forebay.Kernel or a list of them (repeatable)",
    )
    ap.add_argument(
        "--builtins",
        action="store_true",
        help="forebay's own kernels too (they ship as PTX in the wheel)",
    )
    ap.add_argument("--ptx", action="store_true", help="portable PTX only (default arch: sm_75)")
    a = ap.parse_args(argv)
    ks: list[Kernel] = []
    for ref in a.kernels:
        mod, attr = ref.split(":")
        v = getattr(importlib.import_module(mod), attr)
        ks.extend(v if isinstance(v, (list, tuple)) else [v])
    done = bundle(a.bundle_dir, ks, a.arch, builtins=a.builtins, ptx=a.ptx)
    print(f"{len(done)} kernels -> {a.bundle_dir}")


def main(out: str, arch: int | None = None, baseline: bool = False) -> None:
    os.makedirs(out, exist_ok=True)
    for name in KERNELS:
        k = compile_kernel(name, arch)
        cubin, ptx = k.pop("cubin"), k.pop("ptx")
        for x in ("source", "label", "triton"):
            k.pop(x, None)
        if not baseline:
            pathlib.Path(out, f"{name}.cubin").write_bytes(cubin)
        pathlib.Path(out, f"{name}.ptx").write_text(ptx)
        pathlib.Path(out, f"{name}.json").write_text(json.dumps(k, indent=1))
        print(name, k)


if __name__ == "__main__":
    if sys.argv[1:2] == ["bundle"]:
        _bundle_cli(sys.argv[2:])
    elif sys.argv[1:2] == ["--baseline"]:
        main(os.path.normpath(sys.argv[2]), BASELINE_ARCH, baseline=True)
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
