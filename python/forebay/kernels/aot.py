"""Compile forebay's Triton kernels ahead of time for Rust's launcher (forebay-cuda's triton
module): cubin / PTX plus the launch metadata (name, num_warps, shared memory, the parameter count
including Triton's scratch pointers, the source's sha256).

    python -m forebay.kernels.aot OUT_DIR [ARCH]   # NAME.cubin / .ptx / .json for this GPU (or ARCH)
    python -m forebay.kernels.aot --baseline [DIR] # the embedded sm_75 PTX + metadata (+ baseline.rs),
                                                   # by default into the repo's crate
"""
from __future__ import annotations

import json
import os
import re
import sys

def _augment_main(out: str) -> dict:
    return {"x_ptr": "*u8", "out_ptr": out, "part_ptr": "*fp32", "mean_ptr": "*fp32", "geo_ptr": "*fp32",
            "fac_ptr": "*fp32", "ord_ptr": "*i32", "gray_ptr": "*i32", "gam_ptr": "*fp32", "box_ptr": "*i32",
            "norm_ptr": "*fp32", "ev_ptr": "*fp32", "key_ptr": "*i64", "H": "i32", "W": "i32", "CH": "i32",
            "CW": "i32", "T": "i32", "NB": "i32", "FLAGS": "i32", "MODE": "constexpr", "BLOCK": "constexpr"}


def _augment_post(out: str) -> dict:
    return {"x_ptr": "*fp32", "out_ptr": out, "box_ptr": "*i32", "norm_ptr": "*fp32", "ev_ptr": "*fp32",
            "key_ptr": "*i64", "CH": "i32", "CW": "i32", "T": "i32", "FLAGS": "i32", "BLOCK": "constexpr"}


_AUG = "forebay.kernels.augment"
_RA = "forebay.kernels.randaugment"
_DT = {"f32": "*fp32", "bf16": "*bf16", "f16": "*fp16"}

#: kernel (variant) name -> (module, function, Triton signature, constexprs, num_warps). The augment
#: kernels' variants: MODE 0 (the contrast partial sums) and MODE 1 per output dtype.
KERNELS = {
    "crop_resize": ("forebay.kernels.crop_resize", "crop_resize",
                    {"staging": "*u8", "d64": "*i64", "d32": "*i32", "df": "*fp32", "out": "*u8", "dw": "i32",
                     "dh": "i32", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    "augment_main_part": (_AUG, "augment_main", _augment_main("*fp32"), {"MODE": 0, "BLOCK": 1024}, 4),
    **{f"augment_main_{d}": (_AUG, "augment_main", _augment_main(t), {"MODE": 1, "BLOCK": 1024}, 4)
       for d, t in _DT.items()},
    "augment_blur": (_AUG, "augment_blur", {"x_ptr": "*fp32", "y_ptr": "*fp32", "on_ptr": "*i32", "sig_ptr": "*fp32",
                                            "H": "i32", "W": "i32", "T": "i32", "AXIS": "i32", "K": "i32",
                                            "BLOCK": "constexpr"}, {"BLOCK": 1024}, 4),
    **{f"augment_post_{d}": (_AUG, "augment_post", _augment_post(t), {"BLOCK": 1024}, 4) for d, t in _DT.items()},
    "augment_mean": (_AUG, "augment_mean", {"part_ptr": "*fp32", "mean_ptr": "*fp32", "NB": "i32", "INV": "fp32"},
                     {}, 1),
    "ra_hist": (_RA, "ra_hist", {"x_ptr": "*u8", "h_ptr": "*i32", "need_ptr": "*i32", "HW": "i32", "BLOCK": "constexpr"},
                {"BLOCK": 1024}, 4),
    "ra_apply": (_RA, "ra_apply", {"x_ptr": "*u8", "out_ptr": "*u8", "kind_ptr": "*i32", "f_ptr": "*fp32",
                                   "mean_ptr": "*i32", "lut_ptr": "*u8", "mat_ptr": "*fp64", "fill_ptr": "*i32",
                                   "H": "i32", "W": "i32", "BLOCK": "constexpr"}, {"BLOCK": 1024}, 4),
    "ra_lut": (_RA, "ra_lut", {"hist": "*i32", "code": "*i32", "arg": "*fp64", "out": "*u8"}, {}, 4),
    "ra_mean": (_RA, "ra_mean", {"h_ptr": "*i32", "mean_ptr": "*i32", "HW": "i32"}, {}, 1),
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
    # ("block": the kernel's BLOCK constexpr; launchers derive grids from it.)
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
    if baseline:  # the Rust list of embedded kernels (crate::triton includes it)
        rows = "".join(f'    ("{n}", include_str!("{n}.ptx"), include_str!("{n}.json")),\n' for n in KERNELS)
        open(os.path.join(out, "baseline.rs"), "w").write(
            "// Generated by python -m forebay.kernels.aot --baseline: do not edit.\n"
            f"pub(crate) const BASELINE: &[(&str, &str, &str)] = &[\n{rows}];\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--baseline"]:  # [--baseline [DIR]]: DIR defaults to the repo's crate dir
        main(os.path.normpath(sys.argv[2] if len(sys.argv) > 2 else BASELINE_DIR), BASELINE_ARCH, baseline=True)
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
