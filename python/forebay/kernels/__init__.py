"""forebay's custom GPU kernels, single source in Triton: compiled ahead of time (a baseline PTX
embedded in the wheel) or for the actual GPU when a pipeline is built, and launched from Rust
(forebay-cuda's Triton launcher), never from Python per batch."""


_DONE: dict = {}


def ensure_compiled(device: int = 0) -> dict:
    """Compile every built-in Triton kernel for the GPU `device` and hand the cubins to the Rust
    launcher (once per process and GPU architecture). Called when a pipeline is built; on failure
    the kernels run from the embedded baseline PTX and this warns loudly. Returns {name: "runtime"
    or the error}."""
    import json
    import warnings

    from forebay import _forebay

    if not getattr(_forebay, "HAS_CUDA", False):
        return {}
    try:
        import torch

        arch = None
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(device)
            arch = 10 * major + minor
    except Exception:  # noqa: BLE001
        arch = None
    if arch in _DONE:
        return _DONE[arch]
    from forebay.kernels.aot import KERNELS, compile_kernel

    out = {}
    for name in KERNELS:
        try:
            k = compile_kernel(name, arch)
            cubin = k.pop("cubin")
            k.pop("ptx")
            _forebay.register_triton_kernel(name, cubin, json.dumps(k))
            out[name] = "runtime"
        except Exception as e:  # noqa: BLE001 (any failure: the baseline PTX serves)
            out[name] = f"{type(e).__name__}: {e}"
            warnings.warn(f"forebay: compiling GPU kernel {name} for this GPU failed ({out[name]}); it will run "
                          "from the prebuilt baseline PTX, which may be slower", RuntimeWarning, stacklevel=2)
    _DONE[arch] = out
    return out
