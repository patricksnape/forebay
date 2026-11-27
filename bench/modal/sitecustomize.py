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
