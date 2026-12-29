"""The built-in kernels that forebay's Rust executors launch with arguments they compute.

The kernels: augment,
RandAugment, geometric targets, the image engine, blobs, patches, video colour conversion; declared
in the user kernel format (forebay.kernel.Kernel) so that one set of declarations feeds the prebuilt
table (forebay.kernels.aot). grid=() marks a kernel Rust launches: the declaration states its
signature (each pointer's dtype or variant, the scalar types, constexprs, warps), not its launch.
The stages forebay runs from declarations (forebay.heatmap, forebay.mixup, forebay.mosaic) declare
their kernels with them. No Triton import here: the table is read where Triton is absent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from forebay.kernel import Binding, In, Kernel, Name, i64
from forebay.options import DType, DTypeArg

_FLOAT_OUT = (DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16)
_AUG_OUT = (DType.UINT8, DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16)
_WARP = (
    DType.UINT8,
    DType.UINT16,
    DType.INT16,
    DType.INT32,
    DType.INT64,
    DType.FLOAT16,
    DType.BFLOAT16,
    DType.FLOAT32,
)
I64 = i64(0)


def _k(
    fn: str,
    args: dict[str, Binding],
    constexprs: Mapping[str, object] | None = None,
    warps: int = 4,
    name: str | Name | None = None,
    variants: Iterable[Mapping[str, DTypeArg]] = (),
) -> Kernel:
    return Kernel(
        fn,
        args=args,
        grid=(),
        constexprs=dict(constexprs or {}),
        num_warps=warps,
        name=name,
        variants=tuple(variants),
    )


def _ptrs(*names: str, dtype: DType | None = None) -> dict[str, In]:
    return {n: In(n, dtype) for n in names}


def _ints(*names: str) -> dict[str, int]:
    return {n: 0 for n in names}


def _i64s(*names: str) -> dict[str, i64]:
    return {n: I64 for n in names}


def _floats(*names: str) -> dict[str, float]:
    return {n: 0.0 for n in names}


def _augment_main(
    mode: int,
    name: str | Name,
    variants: Iterable[Mapping[str, DTypeArg]],
    x: DType = DType.UINT8,
) -> Kernel:
    return _k(
        "forebay.kernels.augment:augment_main",
        {
            **_ptrs("x_ptr", dtype=x),
            "out_ptr": In("out_ptr"),
            **_ptrs("part_ptr", "mean_ptr", "geo_ptr", "fac_ptr", dtype=DType.FLOAT32),
            **_ptrs("ord_ptr", "gray_ptr", dtype=DType.INT32),
            "gam_ptr": In("gam_ptr", DType.FLOAT32),
            "box_ptr": In("box_ptr", DType.INT32),
            **_ptrs("norm_ptr", "ev_ptr", dtype=DType.FLOAT32),
            "key_ptr": In("key_ptr", DType.INT64),
            "na_ptr": In("na_ptr", DType.FLOAT32),
            "nk_ptr": In("nk_ptr", DType.INT64),
            "sol_ptr": In("sol_ptr", DType.FLOAT32),
            **_ints("H", "W", "CH", "CW", "T", "NB", "FLAGS", "NDIST"),
        },
        {"MODE": mode, "BLOCK": 1024},
        name=name,
        variants=variants,
    )


def declarations() -> list[Kernel]:
    """Every Rust-launched built-in kernel, with the dtype variants prebuilt for it."""
    geo, aug, ra = (
        "forebay.kernels.geometric",
        "forebay.kernels.augment",
        "forebay.kernels.randaugment",
    )
    out_variants = tuple({"out_ptr": d} for d in _AUG_OUT)
    return [
        # Geometric targets (forebay_augment::geometric_exec).
        _k(
            f"{geo}:geometric_warp",
            {
                "src": In("src"),
                "dst": In("dst"),
                "prm": In("prm", DType.FLOAT32),
                **_ints("n_c", "H", "W", "ch", "cw"),
                **_i64s("s_b", "s_c", "s_h", "s_w", "d_b", "d_c", "d_h", "d_w"),
                **_ints("FLAGS", "n_between"),
            },
            {"BLOCK": 512},
            name=Name("geometric_warp", "src"),
            variants=tuple({"src": d, "dst": d} for d in _WARP),
        ),
        _k(
            f"{geo}:geometric_points",
            {
                **_ptrs("src", "dst", "fwd", dtype=DType.FLOAT32),
                **_ptrs("flip", "perm", dtype=DType.INT32),
                **_i64s("per_sample", "K"),
                "D": 0,
                "n_rows": I64,
            },
            {"BLOCK": 256},
            name="geometric_points",
        ),
        _k(
            f"{geo}:geometric_boxes",
            {
                **_ptrs("src", "dst", "fwd", dtype=DType.FLOAT32),
                "per_sample": I64,
                "D": 0,
                "n_rows": I64,
            },
            {"BLOCK": 256},
            name="geometric_boxes",
        ),
        _k(
            f"{geo}:geometric_intrinsics",
            {"src": In("src"), "dst": In("dst"), "m": In("m", DType.FLOAT64), "B": 0},
            {"BLOCK": 128},
            name=Name("geometric_intrinsics", "src"),
            variants=tuple({"src": d, "dst": d} for d in (DType.FLOAT32, DType.FLOAT64)),
        ),
        # Executor plumbing: strided -> contiguous copies (forebay_augment::exec_buf).
        _k(
            "forebay.kernels.arrays:array_copy",
            {
                **_ptrs("src", "dst", dtype=DType.UINT8),
                "n": I64,
                **_i64s(*(f"d{k}" for k in range(1, 6))),
                **_i64s(*(f"s{k}" for k in range(6))),
                "ESIZE": 0,
            },
            {"BLOCK": 512},
            name="array_copy",
        ),
        # The image lane's GPU resize.
        _k(
            "forebay.kernels.image:image_crop_resize",
            {
                "staging": In("staging", DType.UINT8),
                "d64": In("d64", DType.INT64),
                "d32": In("d32", DType.INT32),
                "df": In("df", DType.FLOAT32),
                "out": In("out", DType.UINT8),
                **_ints("dw", "dh", "MODE"),
            },
            {"BLOCK": 256},
            name="image_crop_resize",
        ),
        _k(
            "forebay.kernels.image:image_crop_resize_px",
            {
                "staging": In("staging"),
                "d64": In("d64", DType.INT64),
                "d32": In("d32", DType.INT32),
                "df": In("df", DType.FLOAT32),
                "out": In("out"),
                **_ints("dw", "dh", "MODE", "C"),
            },
            {"BLOCK": 256},
            name=Name("image_crop_resize_px", "out"),
            variants=tuple(
                {"staging": d, "out": d} for d in (DType.UINT8, DType.UINT16, DType.FLOAT32)
            ),
        ),
        # Augment (forebay_augment::augment_exec).
        _augment_main(0, "augment_main_part", ({"out_ptr": DType.FLOAT32},)),
        _augment_main(1, Name("augment_main", "out_ptr"), out_variants),
        # (the same on float32 images in [0, 1])
        _augment_main(0, "augment_main_float_part", ({"out_ptr": DType.FLOAT32},), x=DType.FLOAT32),
        _augment_main(1, Name("augment_main_float", "out_ptr"), out_variants, x=DType.FLOAT32),
        _k(
            f"{aug}:augment_blur",
            {
                **_ptrs("x_ptr", "y_ptr", dtype=DType.FLOAT32),
                "on_ptr": In("on_ptr", DType.INT32),
                "sig_ptr": In("sig_ptr", DType.FLOAT32),
                "ks_ptr": In("ks_ptr", DType.INT32),
                **_ints("H", "W", "T", "AXIS", "K", "BOX"),
            },
            {"BLOCK": 1024},
            name="augment_blur",
        ),
        _k(
            f"{aug}:augment_post",
            {
                "x_ptr": In("x_ptr", DType.FLOAT32),
                "out_ptr": In("out_ptr"),
                "box_ptr": In("box_ptr", DType.INT32),
                **_ptrs("norm_ptr", "ev_ptr", dtype=DType.FLOAT32),
                "key_ptr": In("key_ptr", DType.INT64),
                "na_ptr": In("na_ptr", DType.FLOAT32),
                "nk_ptr": In("nk_ptr", DType.INT64),
                "sol_ptr": In("sol_ptr", DType.FLOAT32),
                **_ints("CH", "CW", "T", "FLAGS", "NDIST"),
            },
            {"BLOCK": 1024},
            name=Name("augment_post", "out_ptr"),
            variants=out_variants,
        ),
        _k(
            f"{aug}:augment_channel_mean",
            {"x_ptr": In("x_ptr"), "mean_ptr": In("mean_ptr", DType.FLOAT32), "HW": 0},
            {"BLOCK": 1024},
            name=Name("augment_channel_mean", "x_ptr"),
            variants=tuple({"x_ptr": d} for d in _AUG_OUT),
        ),
        _k(
            f"{aug}:augment_occlude",
            {
                "img": In("img"),
                "mean": In("mean", DType.FLOAT32),
                "boxes": In("boxes", DType.INT64),
                **_ints("m_boxes", "C", "H", "W"),
                **_i64s("s_b", "s_c", "s_h", "s_w"),
            },
            {"BLOCK": 1024},
            name=Name("augment_occlude", "img"),
            variants=tuple({"img": d} for d in _AUG_OUT),
        ),
        _k(
            f"{aug}:augment_mean",
            {**_ptrs("part_ptr", "mean_ptr", dtype=DType.FLOAT32), "NB": 0, "INV": 0.0},
            warps=1,
            name="augment_mean",
        ),
        # RandAugment (run first by the augment executor).
        _k(
            f"{ra}:randaugment_hist",
            {
                "x_ptr": In("x_ptr", DType.UINT8),
                **_ptrs("h_ptr", "need_ptr", dtype=DType.INT32),
                "HW": 0,
            },
            {"BLOCK": 1024},
            name="randaugment_hist",
        ),
        _k(
            f"{ra}:randaugment_apply",
            {
                **_ptrs("x_ptr", "out_ptr", dtype=DType.UINT8),
                "kind_ptr": In("kind_ptr", DType.INT32),
                "f_ptr": In("f_ptr", DType.FLOAT32),
                "mean_ptr": In("mean_ptr", DType.INT32),
                "lut_ptr": In("lut_ptr", DType.UINT8),
                "mat_ptr": In("mat_ptr", DType.FLOAT32),
                "fill_ptr": In("fill_ptr", DType.INT32),
                **_ints("H", "W"),
            },
            {"BLOCK": 1024},
            name="randaugment_apply",
        ),
        _k(
            f"{ra}:randaugment_lut",
            {
                **_ptrs("hist", "code", dtype=DType.INT32),
                "arg": In("arg", DType.FLOAT64),
                "out": In("out", DType.UINT8),
            },
            name="randaugment_lut",
        ),
        _k(
            f"{ra}:randaugment_mean",
            {**_ptrs("h_ptr", "mean_ptr", dtype=DType.INT32), "HW": 0},
            warps=1,
            name="randaugment_mean",
        ),
        # Blobs, patches, JPEG and video colour conversion (the lanes).
        _k(
            "forebay.kernels.blob:blob_unshuffle",
            {
                **_ptrs("inp", "out", dtype=DType.UINT8),
                "n": I64,
                "elem": 0,
                **_i64s("in_stride", "out_stride"),
            },
            {"BLOCK": 256},
            name="blob_unshuffle",
        ),
        _k(
            "forebay.kernels.blob:rows_gather",
            {
                "pool": In("pool"),
                "index": In("index", DType.INT64),
                "out": In("out"),
                "n": I64,
            },
            {"BLOCK": 256},
            name=Name("rows_gather", "pool"),
            variants=tuple({"pool": d, "out": d} for d in (DType.UINT8, DType.INT32)),
        ),
        _k(
            "forebay.kernels.patch:patch_gather",
            {
                "dec": In("dec", DType.UINT8),
                "s64": In("s64", DType.INT64),
                "s32": In("s32", DType.INT32),
                "c64": In("c64", DType.INT64),
                "c32": In("c32", DType.INT32),
                **_ptrs("out_img", "out_lab", dtype=DType.UINT8),
                **_ints("pd", "ph", "pw", "channels", "esize"),
                "padv": I64,
            },
            {"BLOCK": 64},
            warps=2,
            name="patch_gather",
        ),
        _k(
            "forebay.kernels.patch:patch_intensity",
            {
                "src": In("src"),
                "dst": In("dst", DType.FLOAT32),
                "n": I64,
                **_floats("a0", "scale", "b0", "lo", "hi"),
                "clip": 0,
            },
            {"BLOCK": 1024},
            name=Name("patch_intensity", "src"),
            variants=tuple(
                {"src": d}
                for d in (
                    DType.UINT8,
                    DType.INT16,
                    DType.UINT16,
                    DType.INT32,
                    DType.FLOAT16,
                    DType.FLOAT32,
                )
            ),
        ),
        _k(
            "forebay.kernels.jpeg:jpeg_ycc_to_rgb",
            {
                "py": In("py", DType.UINT8),
                "yp": 0,
                **_ptrs("pcb", "pcr", dtype=DType.UINT8),
                **_ints("cp", "cw", "ch", "hs", "vs", "gray"),
                "out": In("out", DType.UINT8),
                **_ints("w", "h"),
            },
            {"BLOCK": 256},
            name="jpeg_ycc_to_rgb",
        ),
        _k(
            "forebay.kernels.jpeg:jpeg_ycc_to_rgb_batch",
            {"t64": In("t64", DType.INT64), "t32": In("t32", DType.INT32)},
            {"BLOCK": 256},
            name="jpeg_ycc_to_rgb_batch",
        ),
        _k(
            "forebay.kernels.color:color_convert",
            {
                **_ptrs("luma", "chroma", "pv", dtype=DType.UINT8),
                **_ints("pitch", "sw", "sh"),
                "out": In("out", DType.UINT8),
                **_ints("dw", "dh", "planar"),
                **_floats("y_off", "y_scale", "c_scale", "r_cr", "g_cb", "g_cr", "b_cb"),
                **_ints("gbr", "pad"),
                **_floats("rx", "ry", "rw", "rh"),
                **_ints("at", "by_x", "by_y"),
                "MODE": 0,
            },
            {"BLOCK": 256},
            name="color_convert",
        ),
        _k(
            "forebay.kernels.blob:blob_unfilter_rgb8",
            {
                "base": In("base", DType.UINT8),
                "d64": In("d64", DType.INT64),
                "d32": In("d32", DType.INT32),
            },
            {"BLOCK": 128},
            name="blob_unfilter_rgb8",
        ),
    ]
