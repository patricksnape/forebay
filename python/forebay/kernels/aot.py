"""Compile forebay's Triton kernels ahead of time for Rust's launcher (forebay-cuda's triton
module): cubin / PTX plus the launch metadata (name, num_warps, shared memory, the parameter count
including Triton's scratch pointers, the source's sha256).

    python -m forebay.kernels.aot OUT_DIR [ARCH]   # NAME.cubin / .ptx / .json for this GPU (or ARCH)
    python -m forebay.kernels.aot --baseline DIR   # the sm_75 PTX + metadata release builds embed
                                                   # (FOREBAY_TRITON_BASELINE=DIR; tools/build_wheel.sh)
"""
from __future__ import annotations

import json
import os
import re
import sys

def _augment_main(out: str) -> dict:
    return {"x_ptr": "*u8", "out_ptr": out, "part_ptr": "*fp32", "mean_ptr": "*fp32", "geo_ptr": "*fp32",
            "fac_ptr": "*fp32", "ord_ptr": "*i32", "gray_ptr": "*i32", "gam_ptr": "*fp32", "box_ptr": "*i32",
            "norm_ptr": "*fp32", "ev_ptr": "*fp32", "key_ptr": "*i64", "na_ptr": "*fp32", "nk_ptr": "*i64",
            "H": "i32", "W": "i32", "CH": "i32", "CW": "i32", "T": "i32", "NB": "i32", "FLAGS": "i32", "NDIST": "i32",
            "MODE": "constexpr", "BLOCK": "constexpr"}


def _augment_post(out: str) -> dict:
    return {"x_ptr": "*fp32", "out_ptr": out, "box_ptr": "*i32", "norm_ptr": "*fp32", "ev_ptr": "*fp32",
            "key_ptr": "*i64", "na_ptr": "*fp32", "nk_ptr": "*i64", "CH": "i32", "CW": "i32", "T": "i32",
            "FLAGS": "i32", "NDIST": "i32", "BLOCK": "constexpr"}


_AUG = "forebay.kernels.augment"
_RA = "forebay.kernels.randaugment"
_DT = {"f32": "*fp32", "bf16": "*bf16", "f16": "*fp16"}
#: geometric_warp's variants: every dtype a dense target arrives in.
_WARP_DT = {"u8": "*u8", "u16": "*u16", "i16": "*i16", "i32": "*i32", "i64": "*i64", "f16": "*fp16", "bf16": "*bf16", "f32": "*fp32"}

#: kernel (variant) name -> (module, function, Triton signature, constexprs, num_warps). The augment
#: kernels' variants: MODE 0 (the contrast partial sums) and MODE 1 per output dtype.
KERNELS = {
    **{f"geometric_warp_{d}": ("forebay.kernels.geometric", "geometric_warp",
                               {"src": t, "dst": t, "prm": "*fp64", "n_c": "i32", "H": "i32", "W": "i32", "ch": "i32",
                                "cw": "i32", **{k: "i64" for k in ("s_b", "s_c", "s_h", "s_w", "d_b", "d_c", "d_h",
                                                                    "d_w")},
                                "FLAGS": "i32", "BLOCK": "constexpr"}, {"BLOCK": 512}, 4)
       for d, t in _WARP_DT.items()},
    "geometric_points": ("forebay.kernels.geometric", "geometric_points",
                         {"src": "*fp32", "dst": "*fp32", "fwd": "*fp32", "flip": "*i32", "perm": "*i32",
                          "per_sample": "i64", "K": "i64", "D": "i32", "n_rows": "i64", "BLOCK": "constexpr"},
                         {"BLOCK": 256}, 4),
    "geometric_boxes": ("forebay.kernels.geometric", "geometric_boxes",
                        {"src": "*fp32", "dst": "*fp32", "fwd": "*fp32", "per_sample": "i64", "D": "i32",
                         "n_rows": "i64", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    **{f"geometric_intrinsics_{d}": ("forebay.kernels.geometric", "geometric_intrinsics",
                                     {"src": t, "dst": t, "m": "*fp64", "B": "i32", "BLOCK": "constexpr"},
                                     {"BLOCK": 128}, 4) for d, t in (("f32", "*fp32"), ("f64", "*fp64"))},
    "array_copy": ("forebay.kernels.arrays", "array_copy",
                   {"src": "*u8", "dst": "*u8", "n": "i64", **{f"d{k}": "i64" for k in range(1, 6)},
                    **{f"s{k}": "i64" for k in range(6)}, "ESIZE": "i32", "BLOCK": "constexpr"}, {"BLOCK": 512}, 4),
    **{f"mixup_mix_{d}": ("forebay.kernels.mixup", "mixup_mix",
                          {"x": t, "out": t, "lam": "*fp32", "cut": "*i32", "box": "*i64", "B": "i32", "CT": "i32",
                           "H": "i32", "W": "i32", **{k: "i64" for k in ("s_b", "s_c", "s_h", "s_w", "o_b", "o_c", "o_h",
                                                                          "o_w")},
                           "BLOCK": "constexpr"}, {"BLOCK": 512}, 4) for d, t in _DT.items()},
    **{f"mixup_targets_{d}": ("forebay.kernels.mixup", "mixup_targets",
                              {"labels": t, "lam": "*fp32", "out": "*fp32", "B": "i32", "C": "i32", "OFF": "fp32",
                               "ON": "fp32", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4)
       for d, t in (("i64", "*i64"), ("i32", "*i32"))},
    "mosaic_compose": ("forebay.kernels.mosaic", "mosaic_compose",
                       {"img": "*u8", "out": "*u8", "prm": "*fp64", "rect": "*i32", "lut": "*u8", "tabs": "*i32",
                        "flip": "*i32", "S": "i32", "CW": "i32", "fill": "fp32", "HSV": "i32", "BLOCK": "constexpr"},
                       {"BLOCK": 256}, 4),
    "heatmap_gaussian": ("forebay.kernels.heatmap", "heatmap_gaussian",
                         {"pts": "*fp32", "nbr": "*i32", "out": "*fp32", "K": "i32", "H": "i32", "W": "i32",
                          "OH": "i32", "OW": "i32", "sigma": "fp32", "radius": "fp32", "along": "fp32", "snap": "i32",
                          "shift": "fp32", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    "image_crop_resize": ("forebay.kernels.image", "image_crop_resize",
                    {"staging": "*u8", "d64": "*i64", "d32": "*i32", "df": "*fp32", "out": "*u8", "dw": "i32",
                     "dh": "i32", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    "augment_main_part": (_AUG, "augment_main", _augment_main("*fp32"), {"MODE": 0, "BLOCK": 1024}, 4),
    **{f"augment_main_{d}": (_AUG, "augment_main", _augment_main(t), {"MODE": 1, "BLOCK": 1024}, 4)
       for d, t in _DT.items()},
    "augment_blur": (_AUG, "augment_blur", {"x_ptr": "*fp32", "y_ptr": "*fp32", "on_ptr": "*i32", "sig_ptr": "*fp32",
                                            "ks_ptr": "*i32", "H": "i32", "W": "i32", "T": "i32", "AXIS": "i32",
                                            "K": "i32", "BOX": "i32", "BLOCK": "constexpr"}, {"BLOCK": 1024}, 4),
    **{f"augment_post_{d}": (_AUG, "augment_post", _augment_post(t), {"BLOCK": 1024}, 4) for d, t in _DT.items()},
    **{f"augment_channel_mean_{d}": (_AUG, "augment_channel_mean", {"x_ptr": t, "mean_ptr": "*fp32", "HW": "i32",
                                                                    "BLOCK": "constexpr"}, {"BLOCK": 1024}, 4)
       for d, t in _DT.items()},
    **{f"augment_occlude_{d}": (_AUG, "augment_occlude",
                                {"img": t, "mean": "*fp32", "boxes": "*i64", "m_boxes": "i32", "C": "i32", "H": "i32",
                                 "W": "i32", "s_b": "i64", "s_c": "i64", "s_h": "i64", "s_w": "i64",
                                 "BLOCK": "constexpr"}, {"BLOCK": 1024}, 4) for d, t in _DT.items()},
    "augment_mean": (_AUG, "augment_mean", {"part_ptr": "*fp32", "mean_ptr": "*fp32", "NB": "i32", "INV": "fp32"},
                     {}, 1),
    "randaugment_hist": (_RA, "randaugment_hist", {"x_ptr": "*u8", "h_ptr": "*i32", "need_ptr": "*i32", "HW": "i32", "BLOCK": "constexpr"},
                {"BLOCK": 1024}, 4),
    "randaugment_apply": (_RA, "randaugment_apply", {"x_ptr": "*u8", "out_ptr": "*u8", "kind_ptr": "*i32", "f_ptr": "*fp32",
                                   "mean_ptr": "*i32", "lut_ptr": "*u8", "mat_ptr": "*fp64", "fill_ptr": "*i32",
                                   "H": "i32", "W": "i32", "BLOCK": "constexpr"}, {"BLOCK": 1024}, 4),
    "randaugment_lut": (_RA, "randaugment_lut", {"hist": "*i32", "code": "*i32", "arg": "*fp64", "out": "*u8"}, {}, 4),
    "randaugment_mean": (_RA, "randaugment_mean", {"h_ptr": "*i32", "mean_ptr": "*i32", "HW": "i32"}, {}, 1),
    "blob_unshuffle": ("forebay.kernels.blob", "blob_unshuffle",
                       {"inp": "*u8", "out": "*u8", "n": "i64", "elem": "i32", "in_stride": "i64",
                        "out_stride": "i64", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    "patch_gather": ("forebay.kernels.patch", "patch_gather",
                     {"dec": "*u8", "s64": "*i64", "s32": "*i32", "c64": "*i64", "c32": "*i32", "out_img": "*u8",
                      "out_lab": "*u8", "pd": "i32", "ph": "i32", "pw": "i32", "channels": "i32", "esize": "i32",
                      "padv": "i64", "BLOCK": "constexpr"}, {"BLOCK": 64}, 2),
    "jpeg_ycc_to_rgb": ("forebay.kernels.jpeg", "jpeg_ycc_to_rgb",
                         {"py": "*u8", "yp": "i32", "pcb": "*u8", "pcr": "*u8", "cp": "i32", "cw": "i32", "ch": "i32",
                          "hs": "i32", "vs": "i32", "gray": "i32", "out": "*u8", "w": "i32", "h": "i32",
                          "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    "color_convert": ("forebay.kernels.color", "color_convert",
                      {"luma": "*u8", "chroma": "*u8", "pv": "*u8", "pitch": "i32", "sw": "i32", "sh": "i32",
                       "out": "*u8", "dw": "i32", "dh": "i32", "planar": "i32", "y_off": "fp32", "y_scale": "fp32",
                       "c_scale": "fp32", "r_cr": "fp32", "g_cb": "fp32", "g_cr": "fp32", "b_cb": "fp32",
                       "gbr": "i32", "pad": "i32", "rx": "fp32", "ry": "fp32", "rw": "fp32", "rh": "fp32",
                       "MODE": "i32", "BLOCK": "constexpr"}, {"BLOCK": 256}, 4),
    "blob_unfilter_rgb8": ("forebay.kernels.blob", "blob_unfilter_rgb8",
                           {"base": "*u8", "d64": "*i64", "d32": "*i32", "BLOCK": "constexpr"}, {"BLOCK": 128}, 4),
}


#: The prebuilt PTX target: the oldest GPU generation forebay supports (Turing); the driver compiles
#: it for newer GPUs.
BASELINE_ARCH = 75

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



if __name__ == "__main__":
    if sys.argv[1:2] == ["--baseline"]:
        main(os.path.normpath(sys.argv[2]), BASELINE_ARCH, baseline=True)
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
