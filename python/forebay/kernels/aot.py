"""Compile forebay's Triton kernels ahead of time for Rust's launcher (forebay-cuda's triton
module): cubin / PTX plus the launch metadata (name, num_warps, shared memory, the parameter count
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

def _declared() -> dict:
    """Built-in kernels declared as forebay.Kernel (dogfooding the user interface): {variant name:
    (Kernel, dtypes)}."""
    from forebay.heatmap import declarations as heatmap

    out = {}
    for k in heatmap():
        for d in k.variants or ({},):
            out[k.variant(d)] = (k, d)
    return out


DECLARED = _declared()
for _name, (_k, _d) in DECLARED.items():
    _mod, _fn = _k.fn.split(":")
    KERNELS[_name] = (_mod, _fn, _k.signature(_d), dict(_k.constexprs), _k.num_warps)


def source_sha256(name: str) -> str:
    """sha256 of the kernel's source file (found without importing it: no Triton needed)."""
    import hashlib
    import importlib.util

    origin = importlib.util.find_spec(KERNELS[name][0]).origin
    return hashlib.sha256(open(origin, "rb").read()).hexdigest()


def kernel_key(fn_name: str, sig: dict, consts: dict, warps: int, arch: int, sha: str) -> str:
    """The cache key of a compiled kernel: everything that determines the binary, computable
    without Triton (so a cluster node finds its kernels without a compiler)."""
    import hashlib

    return hashlib.sha256(json.dumps([fn_name, list(sig.items()), sorted(consts.items()), warps, arch, sha])
                          .encode()).hexdigest()[:32]


def _compatible(arch: int):
    """Architectures whose cubins run on `arch`: itself, then lower minors of its major."""
    return range(arch, arch // 10 * 10 - 1, -1)


#: The oldest architecture forebay's kernels target (PTX of it runs on every newer GPU).
OLDEST_ARCH = 75


def _load(key: str):
    """A cache entry: its metadata with "cubin" (bytes, or None in a PTX-only entry) and "ptx"."""
    from forebay.kernels import search_dirs

    for d in search_dirs():
        base = os.path.join(d, key)
        if os.path.exists(base + ".json"):
            meta = json.load(open(base + ".json"))
            meta["cubin"] = open(base + ".cubin", "rb").read() if os.path.exists(base + ".cubin") else None
            meta["ptx"] = open(base + ".ptx").read() if os.path.exists(base + ".ptx") else ""
            return meta
    return None


def _store(d: str, key: str, meta: dict, cubin: bytes | None, ptx: str) -> None:
    """Write an entry (cubin None: PTX only)."""
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, key)
    exts = (".ptx", ".json") if cubin is None else (".cubin", ".ptx", ".json")
    if cubin is not None:
        open(base + ".cubin.tmp", "wb").write(cubin)
    open(base + ".ptx.tmp", "w").write(ptx)
    json.dump(meta, open(base + ".json.tmp", "w"))
    for ext in exts:  # (the json last: it marks the entry complete)
        os.replace(base + ext + ".tmp", base + ext)


def _triton_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("triton") is not None


_PTX_WARNED: set = set()


def compile_fn(get_fn, fn_name: str, sig: dict, consts: dict, warps: int, arch: int, sha: str, label: str,
               into: str | None = None, ptx_only: bool = False) -> dict:
    """The kernel for `arch`, in this order: a cached cubin (forebay.kernels.search_dirs; a lower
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
                        warnings.warn(f"forebay: GPU kernel {label} runs from cached PTX for sm_{a}, compiled by the "
                                      f"driver for sm_{arch} (may be slower than a cubin for this GPU)", RuntimeWarning,
                                      stacklevel=3)
                    return dict(hit, cubin=hit["ptx"].encode() + b"\0", source="ptx")
            if not compiling():
                raise KernelNotCached(
                    f"forebay: GPU kernel {label} for sm_{arch} is not in the kernel cache ({search_dirs() or 'none'}; "
                    f"key {kernel_key(fn_name, sig, consts, warps, arch, sha)}) and compiling is off. Build it with "
                    f"forebay.kernels.bundle(DIR, [your kernels], archs=({arch},)) (or ptx=True for one portable "
                    f"bundle) and pass DIR to forebay.kernels.cache(DIR, compile=False).")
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
    k = triton.compile(ASTSource(fn=f, signature=csig, constexprs=consts), target=GPUTarget("cuda", arch, 32),
                       options={"num_warps": warps})
    md = k.metadata
    entry = re.search(r"\.entry\s+\w+\((.*?)\)", k.asm["ptx"], re.S).group(1)
    # ("block": the kernel's BLOCK constexpr; launchers derive grids from it.)
    meta = {"name": md.name, "arch": arch, "num_warps": md.num_warps, "shared": md.shared,
            "params": len(entry.split(",")), "user_params": sum(1 for t in sig.values() if t != "constexpr"),
            "block": consts.get("BLOCK"), "source_sha256": sha, "label": label, "triton": triton.__version__}
    d = into or cache_dir()
    if d:
        try:
            _store(d, kernel_key(fn_name, sig, consts, warps, arch, sha), meta,
                   None if (into and ptx_only) else k.asm["cubin"], k.asm["ptx"])
        except OSError:
            if into:
                raise
            # (an unwritable cache only costs the compile next time)
    return dict(meta, cubin=k.asm["cubin"], ptx=k.asm["ptx"], source="compiled")


def compile_kernel(name: str, arch: int | None = None, into: str | None = None, ptx_only: bool = False) -> dict:
    """Built-in kernel `name` for `arch` (default: this GPU), cached or compiled."""
    import importlib

    mod, fn, sig, consts, warps = KERNELS[name]
    if arch is None:
        import triton

        arch = triton.runtime.driver.active.get_current_target().arch
    return compile_fn(lambda: getattr(importlib.import_module(mod), fn), fn, sig, consts, warps, int(arch),
                      source_sha256(name), name, into, ptx_only)


def bundle(out: str, kernels=(), archs=None, builtins: bool = False, ptx: bool = False) -> list:
    """Build a kernel directory offline for forebay.kernels.cache(out, compile=False): `kernels`
    (forebay.Kernel declarations with `variants`) and, with builtins=True, forebay's own (they
    also ship as PTX in the wheel), for each of `archs` (10 x compute capability). ptx=True: PTX
    only, by default for the oldest architecture (sm_75): one portable bundle the driver compiles
    for any newer GPU (slower code than native cubins); else cubins for `archs` (default: this
    GPU), a cubin for sm_80 also serving sm_86 / sm_89. Needs Triton, not a GPU of those
    architectures. Returns [(name, arch)]; writes out/bundle.json listing them."""
    import triton

    from forebay.kernel import Kernel

    if archs is None:
        archs = (OLDEST_ARCH,) if ptx else (triton.runtime.driver.active.get_current_target().arch,)
    ks = [kernels] if isinstance(kernels, Kernel) else list(kernels)
    for k in ks:
        if not k.variants:
            raise ValueError(f"bundle: kernel {k.fn_name()} declares no variants (Kernel(..., variants=({{column: dtype}}, "
                             f"...)): the dtypes to prebuild)")
    done = []
    for a in archs:
        if builtins:
            for name in KERNELS:
                compile_kernel(name, int(a), into=out, ptx_only=ptx)
                done.append((name, int(a)))
        for k in ks:
            for d in k.variants:
                k.compile(d, int(a), into=out, ptx_only=ptx)
                done.append((k.variant(d), int(a)))
    json.dump({"triton": triton.__version__, "format": "ptx" if ptx else "cubin",
               "kernels": [{"name": n, "arch": a} for n, a in done]},
              open(os.path.join(out, "bundle.json"), "w"), indent=1)
    return done


def _bundle_cli(argv):
    import argparse
    import importlib

    ap = argparse.ArgumentParser(prog="python -m forebay.kernels.aot bundle", description=bundle.__doc__)
    ap.add_argument("out")
    ap.add_argument("--arch", type=int, action="append", help="10 x compute capability (repeatable); default: this GPU")
    ap.add_argument("--kernels", action="append", default=[], metavar="MODULE:ATTR",
                    help="a forebay.Kernel or a list of them (repeatable)")
    ap.add_argument("--builtins", action="store_true", help="forebay's own kernels too (they ship as PTX in the wheel)")
    ap.add_argument("--ptx", action="store_true", help="portable PTX only (default arch: sm_75)")
    a = ap.parse_args(argv)
    ks = []
    for ref in a.kernels:
        mod, attr = ref.split(":")
        v = getattr(importlib.import_module(mod), attr)
        ks.extend(v if isinstance(v, (list, tuple)) else [v])
    done = bundle(a.out, ks, a.arch, builtins=a.builtins, ptx=a.ptx)
    print(f"{len(done)} kernels -> {a.out}")


def main(out: str, arch: int | None = None, baseline: bool = False):
    os.makedirs(out, exist_ok=True)
    for name in KERNELS:
        k = compile_kernel(name, arch)
        cubin, ptx = k.pop("cubin"), k.pop("ptx")
        for x in ("source", "label", "triton"):
            k.pop(x, None)
        if not baseline:
            open(os.path.join(out, f"{name}.cubin"), "wb").write(cubin)
        open(os.path.join(out, f"{name}.ptx"), "w").write(ptx)
        json.dump(k, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
        print(name, k)



if __name__ == "__main__":
    if sys.argv[1:2] == ["bundle"]:
        _bundle_cli(sys.argv[2:])
    elif sys.argv[1:2] == ["--baseline"]:
        main(os.path.normpath(sys.argv[2]), BASELINE_ARCH, baseline=True)
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
