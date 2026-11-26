"""Compile forebay's Triton kernels ahead of time for Rust's launcher: cubin (and PTX) plus the
launch metadata (name, num_warps, shared memory, the parameter count including Triton's scratch
pointers). python -m forebay.kernels.aot OUT_DIR [ARCH] writes NAME.cubin / NAME.ptx / NAME.json
for this GPU (or ARCH, e.g. 75, for the prebuilt baseline)."""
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
            "block": consts.get("BLOCK"), "cubin": k.asm["cubin"], "ptx": k.asm["ptx"]}


def main(out: str, arch: int | None = None):
    os.makedirs(out, exist_ok=True)
    for name in KERNELS:
        k = compile_kernel(name, arch)
        open(os.path.join(out, f"{name}.cubin"), "wb").write(k.pop("cubin"))
        open(os.path.join(out, f"{name}.ptx"), "w").write(k.pop("ptx"))
        json.dump(k, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
        print(name, k)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
