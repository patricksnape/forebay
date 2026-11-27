"""FFCV jobs inside the Modal FFCV image (no forebay there): python ffcv_job.py RUN_ID MODE

  beton   in500 train (packed shards on the Volume) -> FFCV .beton with ffcv-imagenet's ResNet-18 settings
          (max side 400 px, 10% JPEG q90, rest raw; write_imagenet.sh 400 0.10 90) -> Volume ffcv/
  train   the .beton -> container disk (parallel ranged copy), then bench/train/contention.py --loaders ffcv for the
          TRAIN configs, and FFCV loader-alone at 4 workers (CPU- vs memory/PCIe-bound)
Records go to /vol/results/RUN_ID/results.jsonl in the runbook's format (bench/modal/report.py reads them)."""
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

RUN, MODE = sys.argv[1], sys.argv[2]
OUT = pathlib.Path("/vol/results") / RUN
OUT.mkdir(parents=True, exist_ok=True)
BETON_VOL = "/vol/scratch/ffcv/in500-train-400-0.10-90.beton"
BETON = "/local/in500-train-400-0.10-90.beton"
TRAIN = [("resnet18", 160, 1024), ("resnet18", 192, 1024), ("resnet50", 160, 512)]
PY = sys.executable


def _done_train():
    out = set()
    if (OUT / "results.jsonl").exists():
        for line in (OUT / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("results") is not None and r.get("rc") == 0:
                out.add(r.get("tag") or (r["arch"], r["res"], r["batch"]))
    return out


def record(step, **kw):
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(dict(step=step, t=time.strftime("%H:%M:%S"), **kw), default=str) + "\n")
    print(f"[{step}] " + json.dumps(kw, default=str)[:400], flush=True)


def sh(cmd, name, timeout):
    log = OUT / f"{name}.log"
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write(f"$ {' '.join(map(str, cmd))}\n")
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, time.time() - t0, log.read_text(errors="replace")


def pcopy(src, dst, threads=32, chunk=256 << 20):
    """One big file, copied as parallel ranged reads (a Volume read stream is ~0.14 GB/s; many are ~0.5+)."""
    n = os.path.getsize(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    fi, fo = os.open(src, os.O_RDONLY), os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.ftruncate(fo, n)

    def one(off):
        left = min(chunk, n - off)
        while left:
            b = os.pread(fi, min(left, 16 << 20), off)
            os.pwrite(fo, b, off)
            off, left = off + len(b), left - len(b)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, range(0, n, chunk)))
    os.close(fi)
    os.close(fo)
    return n


def env_info():
    r = subprocess.run([PY, "-c", "import ffcv, numpy, torch, numba; print(ffcv.__version__, numpy.__version__, "
                        "torch.__version__, numba.__version__, torch.cuda.is_available())"], capture_output=True, text=True)
    record("ffcv_env", out=(r.stdout + r.stderr).strip()[-600:], cores=len(os.sched_getaffinity(0)))
    return r.returncode == 0


def mode_beton():
    ix = json.loads(open("/vol/packs/datasets__in500__train__folder/index.json").read())
    os.makedirs("/local/scratch", exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        rcs = list(ex.map(lambda p: subprocess.run(["tar", "-xf", "/vol/" + p["part"], "-C", "/local/scratch"]).returncode,
                          ix["parts"]))
    record("stage", root="in500/train/folder", gb=round(ix["bytes"] / 1e9, 2), s=round(time.time() - t0, 1),
           failed=sum(r != 0 for r in rcs))
    root = "/local/scratch/datasets/in500/train/folder"
    rc, dt, log = sh([PY, "-m", "loadbench.convert_ffcv", root, BETON, "--max-res", "400", "--compress", "0.10",
                      "--quality", "90", "--workers", str(len(os.sched_getaffinity(0)))], "beton", 3600)
    size = os.path.getsize(BETON) if os.path.exists(BETON) else 0
    record("beton_write", rc=rc, s=round(dt, 1), gb=round(size / 1e9, 2), img_s=round(ix["files"] / max(dt, 1e-3)),
           tail=log[-600:] if rc != 0 else "")
    if rc == 0:
        os.makedirs(os.path.dirname(BETON_VOL), exist_ok=True)
        t0 = time.time()
        subprocess.run(["cp", BETON, BETON_VOL + ".tmp"], check=True)
        os.rename(BETON_VOL + ".tmp", BETON_VOL)
        record("beton_to_volume", s=round(time.time() - t0, 1), gb=round(size / 1e9, 2))


def mode_train():
    t0 = time.time()
    n = pcopy(BETON_VOL, BETON)
    record("stage", root="ffcv beton", gb=round(n / 1e9, 2), s=round(time.time() - t0, 1),
           gbps=round(n / 1e9 / (time.time() - t0), 3))
    bench = "/home/psnape/git/forebay/bench/train/contention.py"
    done = _done_train()
    for arch, res, batch in TRAIN:
        if (arch, res, batch) in done:
            continue
        tag = f"train-{arch}-{res}"
        rc, dt, log = sh([PY, "-u", bench, "--beton", BETON, "--loaders", "ffcv", "--arch", arch, "--res", str(res),
                          "--batch", str(batch), "--steps", "100"], tag, 1200)
        recs = [json.loads(line[len("TRAINBENCH "):]) for line in log.splitlines() if line.startswith("TRAINBENCH ")]
        record("train", arch=arch, res=res, batch=batch, rc=rc, s=round(dt, 1), results=recs,
               lines=[] if recs else log[-1500:])
    # loader-bound check: FFCV alone at half the workers (scales -> CPU-bound; flat -> memory / PCIe)
    for w in (4,):
        tag = f"ffcv-alone-w{w}"
        if tag in done:
            continue
        rc, dt, log = sh([PY, "-u", bench, "--beton", BETON, "--loaders", "ffcv", "--arch", "resnet18", "--res", "160",
                          "--batch", "1024", "--steps", "60", "--workers", str(w)], tag, 900)
        recs = [json.loads(line[len("TRAINBENCH "):]) for line in log.splitlines() if line.startswith("TRAINBENCH ")]
        record("train", tag=tag, arch="resnet18", res=160, batch=1024, rc=rc, s=round(dt, 1), results=recs,
               lines=[] if recs else log[-1500:])


if __name__ == "__main__":
    t_all = time.time()
    if env_info():
        {"beton": mode_beton, "train": mode_train}[MODE]()
    record("ALL_DONE", s=round(time.time() - t_all, 1))
