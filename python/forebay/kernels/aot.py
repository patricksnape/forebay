"""Compile forebay's Triton kernels ahead of time for Rust's launcher (forebay-cuda's triton
module): cubin / PTX plus the launch metadata (name, num_warps, shared memory, the parameter count
including Triton's scratch pointers, the source's sha256).

    python -m forebay.kernels.aot OUT_DIR [ARCH]   # NAME.cubin / .ptx / .json for this GPU (or ARCH)
    python -m forebay.kernels.aot --baseline       # the embedded sm_75 PTX + metadata, in the crate
"""
from __future__ import annotations

import json
import os
import re
import sys

#: kernel -> (module, function, Triton signature, constexprs, num_warps)
KERNELS = {
    "crop_resize": ("forebay.kernels.crop_resize", "crop_resize",
                    {"staging": "*u8", "d64": "*i64", "d32": "*i32", "df": "*fp32", "out": "*u8", "dw": "i32",
                     "dh": "i32", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
}


#: The prebuilt PTX target: the oldest GPU generation forebay supports (Turing); the driver compiles
#: it for newer GPUs.
BASELINE_ARCH = 75
BASELINE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "crates", "forebay-cuda", "src", "kernels",
                            "triton")


def source_sha256(name: str) -> str:
    """sha256 of the kernel's source file (found without importing it: no Triton needed)."""
    import hashlib
    import importlib.util

    origin = importlib.util.find_spec(KERNELS[name][0]).origin
    return hashlib.sha256(open(origin, "rb").read()).hexdigest()


def compile_kernel(name: str, arch: int | None = None) -> dict:
    import importlib

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    mod, fn, sig, consts, warps = KERNELS[name]
    f = getattr(importlib.import_module(mod), fn)
    target = triton.runtime.driver.active.get_current_target() if arch is None else GPUTarget("cuda", arch, 32)
    k = triton.compile(ASTSource(fn=f, signature=sig, constexprs=consts), target=target, options={"num_warps": warps})
    md = k.metadata
    entry = re.search(r"\.entry\s+\w+\((.*?)\)", k.asm["ptx"], re.S).group(1)
    return {"name": md.name, "arch": target.arch, "num_warps": md.num_warps, "shared": md.shared,
            "params": len(entry.split(",")), "user_params": sum(1 for t in sig.values() if t != "constexpr"),
            "block": consts.get("BLOCK"), "source_sha256": source_sha256(name), "cubin": k.asm["cubin"],
            "ptx": k.asm["ptx"]}


def main(out: str, arch: int | None = None, baseline: bool = False):
    os.makedirs(out, exist_ok=True)
    for name in KERNELS:
        k = compile_kernel(name, arch)
        cubin, ptx = k.pop("cubin"), k.pop("ptx")
        if not baseline:
            open(os.path.join(out, f"{name}.cubin"), "wb").write(cubin)
        open(os.path.join(out, f"{name}.ptx"), "w").write(ptx)
        json.dump(k, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
        print(name, k)


if __name__ == "__main__":
    if sys.argv[1:] == ["--baseline"]:
        main(os.path.normpath(BASELINE_DIR), BASELINE_ARCH, baseline=True)
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
