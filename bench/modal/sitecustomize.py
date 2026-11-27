"""Modal containers (gVisor) hide their CPU and memory limits: state them to forebay in every Python process
the runbook starts (bench script layer; the library itself reads no env)."""
import os

if os.environ.get("BENCH_CORES") or os.environ.get("BENCH_RAM_GB"):
    try:
        import forebay.host as _h

        _h.limits(cores=int(os.environ["BENCH_CORES"]) if os.environ.get("BENCH_CORES") else None,
                  ram_gb=float(os.environ["BENCH_RAM_GB"]) if os.environ.get("BENCH_RAM_GB") else None)
    except Exception as e:  # noqa: BLE001 (never break interpreter start)
        print("sitecustomize: forebay.host.limits failed:", e)

if os.environ.get("BENCH_KERNELS") == "ptx":
    # The wheel's shipped kernels only: nothing cached or compiled, so every built-in Triton kernel runs from the
    # embedded baseline PTX (sm_75, JIT-compiled by the driver for this GPU) - vs the native cubins of normal runs.
    try:
        import forebay.kernels as _k

        _d = "/tmp/forebay-ptx-empty-cache"
        os.makedirs(_d, exist_ok=True)
        _k.cache(_d, compile=False, fallback=True)
    except Exception as e:  # noqa: BLE001
        print("sitecustomize: forebay.kernels.cache (ptx mode) failed:", e)
