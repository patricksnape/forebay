"""forebay benchmarks on Modal: one container, one GPU, an unattended runbook (bench/modal/runbook.py).

  modal run bench/modal/app.py --gpu T4 --cpu 8 --mem-gib 32 --timeout-min 30 --steps smoke
  modal run bench/modal/app.py --gpu A100-40GB --cpu 16 --mem-gib 64 --timeout-min 360 --steps zoo   # every zoo entry
  modal run bench/modal/app.py --gpu A100-40GB --cpu 16 --mem-gib 64 --timeout-min 24 --steps trial \
      --entries mnist_from_loader,lm_nanogpt --quick                                                 # some of them

--reprime datasets/zoo/yolo-lvis/primed drops that prepared prime from the container, so the bench primes there.

Data: the Volume 'forebay-data' mirrors ~/.cache/claude-scratch (bench/modal/upload.py). Some indexes hold
absolute source paths, so the container links /home/psnape/.cache/claude-scratch to the local copy.
Results: /vol/results/<run>/ (synced every 60 s) and bench/modal/results/<run>/ here.
Spend guard: refuses a launch when this month's metered cost (modal billing summary, every app) plus this
run's worst case exceeds the cap (default $25 of the $30/month free credit). A run stops at --timeout-min counted
from its first container's start, also when Modal restarts a preempted container.
"""
import json
import os
import pathlib
import subprocess
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
# The newest local wheel (python/ maturin build --release: the Linux CUDA build of this checkout). Only the client
# has target/wheels; inside the container this module is imported again, where the image is already built and the
# path is never read, so it must not fail there.
_WHEELS = sorted((REPO / "target" / "wheels").glob("forebay-*-cp312-abi3-*.whl"), key=lambda p: p.stat().st_mtime)
if modal.is_local() and not _WHEELS:
    raise SystemExit("no wheel in target/wheels: cd python && maturin build --release")
WHEEL = _WHEELS[-1] if _WHEELS else REPO / "target" / "wheels" / "forebay-0-cp312-abi3-linux_x86_64.whl"

app = modal.App("forebay-bench")
vol = modal.Volume.from_name("forebay-data", create_if_missing=True, version=2)
image = (
    # The local wheel (maturin build on Arch) links Arch's system FFmpeg, so the image installs the same package (a
    # release wheel bundles its own LGPL FFmpeg instead). Python is a
    # standalone 3.12 from uv (Modal's add_python copy fails on the Arch layout).
    modal.Image.from_registry("archlinux:latest", setup_dockerfile_commands=[
        "RUN pacman -Syu --noconfirm --needed gcc curl ffmpeg libx11 libxext libxrender glib2 expat libffi libxcb mesa libsndfile "
        "fio pciutils procps-ng rsync && pacman -Scc --noconfirm",
        "RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh && "
        "export UV_PYTHON_INSTALL_DIR=/opt/py && uv python install 3.12 && "
        "ln -sf $(readlink -f $(uv python find --managed-python 3.12)) /usr/local/bin/python && "
        "rm -f /opt/py/cpython-3.12*/lib/python3.12/EXTERNALLY-MANAGED && ln -sf /usr/local/bin/python /usr/local/bin/python3 && "
        "python -m ensurepip && python -m pip --version"])
    .uv_pip_install(requirements=[str(HERE / "requirements.txt")],
                    extra_index_url="https://download.pytorch.org/whl/cu130",
                    extra_options="--index-strategy unsafe-best-match")
    # torchaudio for TalkVerse's own dataset class (zoo/s2v_talkverse reference); no build for torch 2.14 exists, and
    # 2.11's resample (all it uses) works against it, as on the local machine.
    .run_commands("python -m pip install --no-deps torchaudio==2.11.0 --extra-index-url https://download.pytorch.org/whl/cu130")
    .add_local_file(str(WHEEL), f"/wheels/{WHEEL.name}", copy=True)
    .run_commands(f"python -m pip install --no-deps /wheels/{WHEEL.name}")
    # python files newer than the wheel (python-only edits) overlay the installed package
    .add_local_dir(str(REPO / "python" / "forebay"), "/src/forebay", copy=True, ignore=["**/__pycache__", "*.so"])
    .run_commands('cp -r /src/forebay/. "$(python -c \'import forebay, os; print(os.path.dirname(forebay.__file__))\')/"')
    # The language-model entries' environment (zoo/requirements-llm.txt: TRL needs transformers 5).
    .add_local_file(str(REPO / "zoo" / "requirements-llm.txt"), "/src/requirements-llm.txt", copy=True)
    .run_commands("uv venv --python /usr/local/bin/python /opt/llm",
                  "uv pip install --python /opt/llm/bin/python torch==2.14.1 nvidia-ml-py "
                  "--index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple",
                  f"uv pip install --python /opt/llm/bin/python -r /src/requirements-llm.txt /wheels/{WHEEL.name}",
                  'cp -r /src/forebay/. "$(/opt/llm/bin/python -c \'import forebay, os; '
                  'print(os.path.dirname(forebay.__file__))\')/"')
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO / "zoo"), "/home/psnape/git/forebay/zoo", ignore=["**/__pycache__"])
    .add_local_dir(str(REPO / "bench" / "loadbench"), "/home/psnape/git/forebay/bench/loadbench",   # (flow_raft)
                   ignore=["**/__pycache__"])
    .add_local_dir(str(REPO / "bench" / "train"), "/home/psnape/git/forebay/bench/train", ignore=["**/__pycache__"])
    .add_local_file(str(HERE / "runbook.py"), "/bench/runbook.py")
    .add_local_file(str(REPO / "target" / "release" / "examples" / "nvjpeg_batch_bench"), "/bench/nvjpeg_batch_bench")
    .add_local_file(str(HERE / "sitecustomize.py"), "/bench/site/sitecustomize.py")
)


@app.function(image=image, volumes={"/vol": vol}, gpu="T4", cpu=8.0, memory=32768, timeout=30 * 60)
def run(run_id: str, steps: str, cores: int, ram_gb: float, repeats: int = 1, entries: str = "", zoo_box: int = 0,
        quick: bool = False, budget_s: float = 30 * 60, reprime: str = ""):
    import sys
    import threading
    t0 = time.time()
    started = pathlib.Path("/vol/results") / run_id / "started"
    if not started.exists():
        started.parent.mkdir(parents=True, exist_ok=True)
        started.write_text(str(t0))
        vol.commit()
    left = float(started.read_text()) + budget_s - 60 - t0   # (a minute to return the results)
    done = threading.Event()

    def sync():                                  # results reach the Volume every 60 s (a lost run loses <= 1 min)
        while not done.wait(60):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("commit failed:", e, flush=True)

    threading.Thread(target=sync, daemon=True).start()
    env = dict(os.environ, BENCH_CORES=str(cores), BENCH_RAM_GB=str(ram_gb), PYTHONPATH="/bench/site",
               RUNBOOK_REPEATS=str(repeats), RUNBOOK_ENTRIES=entries, RUNBOOK_QUICK="1" if quick else "0",
               RUNBOOK_REPRIME=reprime,
               **({"RUNBOOK_ZOO_FULL_BOX": str(zoo_box)} if zoo_box else {}))
    try:
        rc = subprocess.run([sys.executable, "/bench/runbook.py", run_id, steps], env=env, timeout=max(left, 1)).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    done.set()
    vol.commit()
    out = pathlib.Path("/vol/results") / run_id
    files = {}
    for f in out.glob("*"):
        if f.is_file() and f.stat().st_size < 4_000_000:
            files[f.name] = f.read_text(errors="replace")
    return dict(rc=rc, wall_s=time.time() - t0, files=files)



# FFCV in its own image: FFCV 1.0.x needs numpy 1.x, numba and pkg-config'd OpenCV + libjpeg-turbo (conda-forge),
# which clash with forebay's environment. Same trainer code (bench/train/contention.py), same torch build.
ffcv_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "pkg-config", "libopencv-dev", "libturbojpeg0-dev")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/home/psnape/git/forebay/bench/loadbench"})
    .pip_install("numpy<2", "numba", "torch==2.14.1", "torchvision==0.29.1",
                 extra_index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("pkg-config --modversion opencv4 libturbojpeg && python -m pip install ffcv==1.0.2 nvidia-ml-py "
                  "&& python -c 'import ffcv; print(ffcv.__version__)'")
    .add_local_dir(str(REPO / "zoo"), "/home/psnape/git/forebay/zoo", ignore=["**/__pycache__"])
    .add_local_dir(str(REPO / "bench" / "loadbench"), "/home/psnape/git/forebay/bench/loadbench",
                   ignore=["**/__pycache__"])
    .add_local_dir(str(REPO / "bench" / "train"), "/home/psnape/git/forebay/bench/train", ignore=["**/__pycache__"])
    .add_local_file(str(HERE / "ffcv_job.py"), "/bench/ffcv_job.py")
)


@app.function(image=ffcv_image, volumes={"/vol": vol}, cpu=8.0, memory=32768, timeout=30 * 60)   # (gpu per call)
def run_ffcv(run_id: str, mode: str):
    import sys
    import threading
    t0 = time.time()
    done = threading.Event()

    def sync():                                  # as run(): results reach the Volume every 60 s (preemption)
        while not done.wait(60):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("commit failed:", e, flush=True)

    threading.Thread(target=sync, daemon=True).start()
    p = subprocess.run([sys.executable, "/bench/ffcv_job.py", run_id, mode], text=True)
    done.set()
    vol.commit()
    out = pathlib.Path("/vol/results") / run_id
    files = {f.name: f.read_text(errors="replace") for f in out.glob("*") if f.is_file() and f.stat().st_size < 4_000_000}
    return dict(rc=p.returncode, wall_s=time.time() - t0, files=files)


# --- spend guard
GPU_H = {None: 0.0, "T4": 0.59, "L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95}
CPU_H, MEM_H = 0.0473, 0.008                     # per core-hour, per GiB-hour (modal billing rates, 2026-11-27)
LEDGER = HERE / "results" / "ledger.jsonl"


def rate_h(gpu, cpu, mem_gib):
    name, _, n = (gpu or "").partition(":")   # ("T4:2": two T4s)
    return GPU_H[name or None] * int(n or 1) + cpu * CPU_H + mem_gib * MEM_H


def month_metered():
    modal_bin = pathlib.Path(os.sys.executable).parent / "modal"
    r = subprocess.run([str(modal_bin), "billing", "summary", "--json"], capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["metered_cost"])


@app.local_entrypoint()
def main(steps: str = "smoke", gpu: str = "T4", cpu: float = 8.0, mem_gib: int = 32, timeout_min: int = 30,
         cap: float = 25.0, repeats: int = 1, sweep_cores: str = "", ffcv: str = "", entries: str = "",
         zoo_box: int = 0, quick: bool = False, reprime: str = ""):
    """One container (steps), or with --sweep-cores "4,8,16" one container per core level (cpu=(k, k): the only
    CPU limit gVisor enforces; taskset inside does nothing) running the 'sweep' steps."""
    levels = [int(x) for x in sweep_cores.split(",") if x] or [int(cpu)]
    if sweep_cores:
        steps = "sweep"
    if ffcv:                                     # FFCV image: "beton" (CPU only) or "train" (GPU)
        steps = f"ffcv-{ffcv}"
        if ffcv == "beton":
            gpu = None
    r_hs = [rate_h(gpu, k, mem_gib) for k in levels]
    worst = sum(r_hs) * (timeout_min + 10) / 60     # + image build / container start, per container
    spent = month_metered()
    print(f"spend guard: metered ${spent:.2f} this month, worst case ${worst:.2f} ({len(levels)} container(s)), "
          f"cap ${cap:.2f}")
    if spent + worst > cap:
        raise SystemExit(f"REFUSED: ${spent:.2f} + ${worst:.2f} > ${cap:.2f}")
    failed = []
    for k, r_h in zip(levels, r_hs):
        run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{gpu or 'cpu'}-{steps.replace(',', '+')}" + (f"-c{k}" if sweep_cores else "")
        t0 = time.time()
        res, err = None, None
        try:
            # request = limit: cores-per-GPU numbers mean what they say, and nothing bursts onto the bill
            opts = dict(gpu=gpu, cpu=(k, k), memory=(mem_gib * 1024, mem_gib * 1024), timeout=timeout_min * 60)
            if ffcv:
                res = run_ffcv.with_options(**opts).remote(run_id, ffcv)
            else:
                res = run.with_options(**opts).remote(run_id, steps, k, mem_gib * 1.073741824, repeats, entries, zoo_box, quick,
                                                   timeout_min * 60, reprime)
        except Exception as e:                   # the spend is logged either way
            err = repr(e)[:500]
        cs = time.time() - t0
        # Billed time is the container's: the client also waits for capacity (A100 x4: 6 min run, 50 min client).
        # Without a result (the call failed) the client time is the upper bound.
        bs = res["wall_s"] if res else cs
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(dict(run=run_id, gpu=gpu, cpu=k, mem_gib=mem_gib, rc=res and res["rc"], err=err,
                                     wall_s=res and res["wall_s"], client_s=cs, cost_est=r_h * bs / 3600,
                                     t=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
        print(f"container {bs:.0f} s (client {cs:.0f} s), est ${r_h * bs / 3600:.2f}")
        if res:
            d = HERE / "results" / run_id
            d.mkdir(parents=True, exist_ok=True)
            for name, text in res["files"].items():
                (d / name).write_text(text)
                entry, dot, rest = name.partition(".")
                if dot and rest == "workers.json" and (REPO / "zoo" / entry).is_dir():
                    (REPO / "zoo" / entry / rest).write_text(text)   # (the counts found there: commit them)
            print("rc", res["rc"], "->", d)
        if err:
            failed.append(err)
    if failed:
        raise SystemExit("remote failed: " + " | ".join(failed))
