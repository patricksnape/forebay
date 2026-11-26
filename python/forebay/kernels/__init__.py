"""forebay's custom GPU kernels, single source in Triton: compiled ahead of time (a baseline PTX
embedded in the wheel) or for the actual GPU when a pipeline is built, and launched from Rust
(forebay-cuda's Triton launcher), never from Python per batch. Neither path needs PyTorch or JAX:
Triton compiles for the GPU the driver reports, and without Triton (or when it fails) the
embedded baseline runs, with a warning."""
import os



_DONE: dict = {}


_CACHE = {"dir": os.path.join(os.path.expanduser("~"), ".cache", "forebay", "kernels"), "compile": True}
#: Kernels prebuilt into the wheel (forebay.kernels.bundle at build time): a read-only cache layer.
PREBUILT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prebuilt")


class KernelNotCached(RuntimeError):
    """A kernel this GPU needs is not in the kernel cache and compiling is off
    (forebay.kernels.cache(path, compile=False))."""


def cache(path, *, compile: bool = True) -> None:
    """Where compiled Triton kernels (built-in and yours) are cached and loaded from (default
    ~/.cache/forebay/kernels; None: no disk cache).

    compile=False: load only. Every kernel must be in `path` (or prebuilt into the wheel) for this
    GPU's architecture (a cubin for sm_80 also serves sm_86 / sm_89): build such a directory
    offline with forebay.kernels.bundle (python -m forebay.kernels.bundle) and ship it with the job.
    A missing kernel raises KernelNotCached; nothing is compiled at run time and the prebuilt-PTX
    fallback is not used."""
    _CACHE["dir"] = None if path is None else os.fspath(path)
    _CACHE["compile"] = bool(compile)
    _DONE.clear()


def cache_dir() -> str | None:
    """The kernel cache directory (forebay.kernels.cache sets it)."""
    return _CACHE["dir"]


def compiling() -> bool:
    """Whether kernels missing from the cache are compiled (forebay.kernels.cache(compile=))."""
    return _CACHE["compile"]


def bundle(out, kernels=(), archs=None, builtins: bool = True) -> list:
    """Build a kernel directory offline to ship to machines without a compiler (see
    forebay.kernels.aot.bundle; CLI: python -m forebay.kernels.aot bundle)."""
    from forebay.kernels.aot import bundle as b

    return b(os.fspath(out), kernels, archs, builtins)


def search_dirs() -> list:
    """Where cached kernels are looked up, in order: the cache directory, then the wheel's prebuilt
    kernels."""
    return [d for d in (_CACHE["dir"], PREBUILT) if d and os.path.isdir(d)]


def ensure_compiled(device: int = 0) -> dict:
    """Load or compile every built-in Triton kernel for the GPU `device` and hand the cubins to the
    Rust launcher (once per process and GPU architecture). Called when a pipeline is built. Cached
    kernels (forebay.kernels.cache, the wheel's prebuilt ones) load without Triton; the others are
    compiled. If that fails (no Triton), they run from the embedded baseline PTX and this warns
    loudly; with compile=False a missing kernel raises KernelNotCached instead. Returns {name:
    "cached" / "compiled" or the error}."""
    import json
    import warnings

    from forebay import _forebay

    if not getattr(_forebay, "HAS_CUDA", False):
        return {}
    try:
        major, minor = _forebay.cuda_compute_capability(int(device))
        arch = 10 * major + minor
    except RuntimeError:  # (no usable GPU: nothing to compile for)
        return {}
    if arch in _DONE:
        return _DONE[arch]
    from forebay.kernels.aot import KERNELS, compile_kernel

    out, failed = {}, []
    for name in KERNELS:
        try:
            k = compile_kernel(name, arch)
        except KernelNotCached:
            raise
        except Exception as e:  # noqa: BLE001 (any failure: the baseline PTX serves)
            out[name] = f"{type(e).__name__}: {e}"
            failed.append(name)
            continue
        out[name] = k.pop("source")
        _forebay.register_triton_kernel(name, k.pop("cubin"), json.dumps({x: v for x, v in k.items() if x != "ptx"}))
    if failed:
        why = out[failed[0]]
        warnings.warn(f"forebay: {len(failed)} GPU kernels could not be loaded or compiled for sm_{arch} ({why}); they "
                      f"run from the prebuilt baseline PTX (compiled by the driver; may be slower). Install Triton, "
                      f"or ship them with forebay.kernels.bundle and forebay.kernels.cache(path, compile=False).",
                      RuntimeWarning, stacklevel=2)
    _DONE[arch] = out
    return out
