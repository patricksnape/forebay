"""forebay's custom GPU kernels, single source in Triton.

Compiled ahead of time (a baseline PTX
embedded in the wheel) or for the actual GPU when a pipeline is built, and launched from Rust
(forebay-gpu's Triton launcher), never from Python per batch. Neither path needs PyTorch or JAX:
Triton compiles for the GPU the driver reports, and without Triton (or when it fails) the
embedded baseline runs, with a warning."""

import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, TypedDict

from forebay._once import once

if TYPE_CHECKING:
    from forebay.kernel import Kernel


class _Cache(TypedDict):
    dir: str | None
    compile: bool
    fallback: bool


_DONE: dict[int, dict[str, str]] = {}


_CACHE: _Cache = {
    "dir": os.path.join(os.path.expanduser("~"), ".cache", "forebay", "kernels"),
    "compile": True,
    "fallback": True,
}
#: Kernels prebuilt into the wheel (forebay.kernels.bundle at build time): a read-only cache layer.
PREBUILT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prebuilt")


class KernelNotCached(RuntimeError):
    """A kernel this GPU needs is not in the kernel cache and compiling is off.

    Set by forebay.kernels.cache(cache_dir, compile=False)."""


def cache(
    cache_dir: str | os.PathLike[str] | None, *, compile: bool = True, fallback: bool = True
) -> None:
    """Where compiled Triton kernels (built-in and yours) are cached and loaded from.

    Default ~/.cache/forebay/kernels; None: no disk cache.

    compile=False: load only, nothing is compiled by Triton at run time. Your kernels must be in
    `cache_dir`: a cubin for this GPU (sm_80's also serves sm_86 / sm_89) or PTX of an older
    architecture (the driver compiles it; slower code, a warning). Build such a directory offline
    with forebay.kernels.bundle (python -m forebay.kernels.aot bundle; ptx=True: one portable
    bundle) and ship it with the job; a missing kernel raises KernelNotCached. forebay's built-ins
    load from `cache_dir` too when there, else from the PTX the wheel embeds (with a warning);
    fallback=False makes that a KernelNotCached as well (native code guaranteed)."""
    _CACHE["dir"] = None if cache_dir is None else os.fspath(cache_dir)
    _CACHE["compile"] = bool(compile)
    _CACHE["fallback"] = bool(fallback)
    _DONE.clear()


def cache_dir() -> str | None:
    """The kernel cache directory (forebay.kernels.cache sets it)."""
    return _CACHE["dir"]


def compiling() -> bool:
    """Whether kernels missing from the cache are compiled (forebay.kernels.cache(compile=))."""
    return _CACHE["compile"]


def bundle(
    bundle_dir: str | os.PathLike[str],
    kernels: "Kernel | Iterable[Kernel]" = (),
    archs: Iterable[int] | None = None,
    builtins: bool = False,
    ptx: bool = False,
) -> list[tuple[str, int]]:
    """Build a kernel directory offline to ship to machines without a compiler.

    Cubins for `archs`,
    or (ptx=True) one portable sm_75 PTX bundle (see forebay.kernels.aot.bundle; CLI: python -m
    forebay.kernels.aot bundle)."""
    from forebay.kernels.aot import bundle as b

    return b(os.fspath(bundle_dir), kernels, archs, builtins, ptx)


def search_dirs() -> list[str]:
    """Where cached kernels are looked up, in order.

    The cache directory, then the wheel's prebuilt
    kernels."""
    return [d for d in (_CACHE["dir"], PREBUILT) if d and os.path.isdir(d)]


def ensure_compiled(device: int = 0) -> dict[str, str]:
    """Load or compile each built-in Triton kernel for `device`'s GPU; give them to Rust's launcher.

    Once per process and GPU architecture. Called when a pipeline is built. Cached
    kernels (forebay.kernels.cache) load without Triton; the others are compiled. Kernels neither
    cached nor compiled (no Triton, or compile=False) run from the wheel's embedded sm_75 PTX and
    this warns loudly; with cache(..., fallback=False) that raises KernelNotCached instead. Returns
    {name: "cached" / "compiled" / "ptx" or why not}."""
    from forebay import _forebay

    if not getattr(_forebay, "HAS_CUDA", False):
        return {}
    try:
        major, minor = _forebay.cuda_compute_capability(int(device))
        arch = 10 * major + minor
    except RuntimeError:
        # No usable GPU: nothing to compile for.
        return {}
    return once(_DONE, arch, lambda: _compile_all(arch))


def _compile_all(arch: int) -> dict[str, str]:
    """Load or compile every built-in kernel for `arch`; register it with Rust (ensure_compiled)."""
    import json
    import warnings

    from forebay import _forebay, log
    from forebay.kernels.aot import KERNELS, compile_kernel

    out: dict[str, str] = {}
    failed: list[str] = []
    for name in KERNELS:
        try:
            k = compile_kernel(name, arch)
        except KernelNotCached as e:
            if not _CACHE["fallback"]:
                raise KernelNotCached(
                    f"{e} (forebay.kernels.cache(..., fallback=False): the wheel's embedded PTX is "
                    f"not used)"
                ) from None
            out[name] = f"KernelNotCached: {name}"
            failed.append(name)
            continue
        except Exception as e:  # noqa: BLE001
            # Any failure: the baseline PTX serves.
            out[name] = f"{type(e).__name__}: {e}"
            failed.append(name)
            continue
        out[name] = k.pop("source")
        _forebay.register_triton_kernel(
            name, k.pop("cubin"), json.dumps({x: v for x, v in k.items() if x != "ptx"})
        )
    if compiled := sum(source == "compiled" for source in out.values()):
        log._emit(log.Level.INFO, "kernels", f"{compiled} GPU kernels compiled for sm_{arch}")
    if failed:
        why = out[failed[0]]
        # Points at the caller of ensure_compiled, past once and its lambda.
        warnings.warn(
            f"forebay: {len(failed)} GPU kernels could not be loaded or compiled for sm_{arch} "
            f"({why}); they run from the prebuilt baseline PTX (compiled by the driver; may be "
            "slower). Install Triton, or ship them with forebay.kernels.bundle and "
            "forebay.kernels.cache(path, compile=False).",
            RuntimeWarning,
            stacklevel=5,
        )
    return out
