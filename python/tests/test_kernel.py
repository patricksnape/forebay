"""forebay.kernel.Kernel: user Triton kernels declared as data, launched from Rust (DLPack input,
outputs allocated by forebay); several launches with scratch outputs; constant tables; keyed
randomness equal to the built-in draws; the disk cache, offline bundles and the load-only mode;
built-ins on the same path (Heatmaps)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import triton.language as tl  # noqa: E402

import forebay as fb  # noqa: E402
from forebay import kernel as K  # noqa: E402
from forebay import kernels  # noqa: E402
from forebay.kernels.rand import uniform as k_uniform  # noqa: E402


@triton.jit
def scale_add(x, t, out, n, gain, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(x + i, mask=m).to(tl.float32)
    tl.store(out + i, v * gain + tl.load(t + i % 4), mask=m)


@triton.jit
def row_sum(x, out, cols, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    for c in range(0, cols, BLOCK):
        j = c + tl.arange(0, BLOCK)
        acc += tl.load(x + r * cols + j, mask=j < cols, other=0.0).to(tl.float32)
    tl.store(out + r, tl.sum(acc, 0))


@triton.jit
def draws(keys, out, OP: tl.constexpr):
    s = tl.program_id(0)
    tl.store(out + s, k_uniform(tl.load(keys + s), OP, 3))


def rows(column="x", block=128, variants=()):
    return K.Kernel(
        row_sum,
        args={
            "x": fb.kernel.In(column),
            "out": fb.kernel.Out("s", fb.DType.FLOAT32, (K.dim(column, 0),)),
            "cols": K.numel(column) // K.dim(column, 0),
        },
        grid=(K.dim(column, 0),),
        constexprs={"BLOCK": block},
        variants=variants,
    )


def test_user_kernel_chain_tables_and_dtypes():
    table = np.array([0.0, 1.0, 2.0, 3.0], np.float32)
    ks = [
        K.Kernel(
            scale_add,
            args={
                "x": fb.kernel.In("img"),
                "t": table,
                "out": fb.kernel.Out("y", fb.DType.FLOAT32, K.like("img"), keep=False),
                "n": K.numel("img"),
                "gain": 2.0,
            },
            grid=(K.cdiv(K.numel("img"), 256),),
            constexprs={"BLOCK": 256},
        ),
        K.Kernel(
            row_sum,
            args={
                "x": fb.kernel.In("y"),
                "out": fb.kernel.Out("s", fb.DType.FLOAT32, (K.dim("img", 0),)),
                "cols": K.numel("img") // K.dim("img", 0),
            },
            grid=(K.dim("img", 0),),
            constexprs={"BLOCK": 128},
        ),
    ]
    for dt in (torch.uint8, torch.float32, torch.float16):
        x = (torch.arange(5 * 3 * 7 * 9, device="cuda") % 200).to(dt).view(5, 3, 7, 9)
        out = K.run(ks, {"img": x})
        # y is scratch.
        assert set(out) == {"s"}
        t = torch.as_tensor(table, device="cuda")[torch.arange(x.numel(), device="cuda") % 4]
        assert torch.allclose(
            out["s"], (x.float().reshape(-1) * 2 + t).view(5, -1).sum(1), rtol=1e-5
        ), dt


def test_strided_inputs_are_made_contiguous():
    x = torch.arange(64, dtype=torch.float32, device="cuda").view(8, 8).t()
    assert torch.allclose(K.run(rows(), {"x": x})["s"], x.sum(1))


def test_keyed_draws_equal_the_built_in_ones():
    # Draw keys are int64 bit patterns.
    keys = np.array([0, 5, 1 << 40, 123456789, -1, -(1 << 62)], np.int64)
    k = K.Kernel(
        draws,
        args={"keys": K.DRAWS, "out": fb.kernel.Out("u", fb.DType.FLOAT64, (K.samples(),))},
        grid=(K.samples(),),
        constexprs={"OP": 300},
    )
    # d picks the GPU.
    got = K.run(k, {"d": torch.zeros(1, device="cuda")}, draws=keys)["u"]
    assert np.array_equal(got.cpu().numpy(), fb.random.uniform(keys, 300, 3))


def test_bindings_are_checked():
    k = K.Kernel(
        row_sum,
        args={"x": fb.kernel.In("x"), "out": fb.kernel.Out("s", fb.DType.FLOAT32, (4,))},
        grid=(4,),
        constexprs={"BLOCK": 32},
    )
    with pytest.raises(ValueError, match="missing"):
        K.run(k, {"x": torch.zeros(4, 4, device="cuda")})


def test_disk_cache_bundle_and_load_only(tmp_path):
    old = (kernels.cache_dir(), kernels.compiling(), kernels._CACHE["fallback"])
    arch = K._arch(0)
    cache, ship, portable = tmp_path / "cache", tmp_path / "ship", tmp_path / "portable"
    x = torch.rand(6, 10, device="cuda")
    try:
        kernels.cache(cache)
        k = rows(block=64, variants=({"x": fb.DType.FLOAT32},))
        assert (
            k.compile({"x": "float32"}, arch)["source"] == "compiled"
            and len(list(cache.glob("*.json"))) == 1
        )
        assert k.compile({"x": "float32"}, arch)["source"] == "cached"
        # Native cubins (built-ins too) to ship; copied from the cache where it holds them.
        done = kernels.bundle(ship, [k], archs=(arch,), builtins=True)
        assert (k.variant({"x": "float32"}), arch) in done and (ship / "bundle.json").exists()
        kernels.cache(ship, compile=False, fallback=False)
        assert set(kernels.ensure_compiled(0).values()) == {"cached"}
        assert torch.allclose(K.run(k, {"x": x})["s"], x.sum(1), rtol=1e-5)
        with pytest.raises(fb.errors.KernelNotCached, match="bundle"):
            # Not in the bundle: a loud error, no compile.
            K.run(rows(block=32), {"x": x})
        # One portable PTX bundle (sm_75, the oldest target): the driver compiles it for this GPU.
        kernels.cache(cache)
        kernels.bundle(portable, [k], ptx=True)
        assert not list(portable.glob("*.cubin")) and list(portable.glob("*.ptx"))
        kernels.cache(portable, compile=False)
        with pytest.warns(RuntimeWarning, match="PTX"):
            c = k.compile({"x": "float32"}, arch)
        assert c["source"] == "ptx"
        with pytest.warns(RuntimeWarning, match="baseline PTX"):
            # Built-ins absent: the wheel's PTX serves (fallback=True).
            kernels.ensure_compiled(0)
        with pytest.raises(fb.errors.KernelNotCached, match="fallback=False"):
            kernels.cache(portable, compile=False, fallback=False)
            kernels.ensure_compiled(0)
    finally:
        kernels.cache(old[0], compile=old[1], fallback=old[2])


def test_heatmaps_run_through_the_kernel_interface():
    from forebay.heatmap import apply, apply_reference, declarations

    assert declarations()[0].name == "heatmap_gaussian"
    pts = torch.rand(3, 7, 2, device="cuda") * 60
    hm = fb.Heatmaps(stride=2)
    assert torch.allclose(apply(pts, hm, 64, 64), apply_reference(pts, hm, 64, 64), atol=1e-5)


def test_pipeline_kernel_stage():
    st = K.KernelStage([rows("image")], seed=3)
    b = {"image": torch.ones(4, 3, 5, 5, device="cuda"), "draw": np.arange(4)}
    out = st(b)
    assert (
        torch.equal(out["s"], torch.full((4,), 75.0, device="cuda")) and out["image"] is b["image"]
    )
