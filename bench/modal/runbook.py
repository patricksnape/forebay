"""Unattended runbook inside the Modal container: python runbook.py RUN_ID STEPS (comma list or 'smoke').

Every step runs in a subprocess with a time box; a failure is logged and the next step runs. Each step
appends one JSON line to /vol/results/RUN_ID/results.jsonl and writes its log to <step>.log."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
import time

RUN, STEPS = sys.argv[1], sys.argv[2]
ROOT = os.environ.get("RUNBOOK_ROOT", "")              # (local dry run: a prefix for /vol and /local)
OUT = pathlib.Path(ROOT + "/vol/results") / RUN
OUT.mkdir(parents=True, exist_ok=True)
VOLS = pathlib.Path(ROOT + "/vol/scratch")              # the uploaded mirror of ~/.cache/claude-scratch
LOCAL = pathlib.Path(ROOT + "/local/scratch")           # container disk (the "NVMe" copy)
S = "/home/psnape/.cache/claude-scratch"         # indexes hold absolute paths under here
ZOO = "/home/psnape/git/forebay/zoo"
PY = sys.executable
LLM_PY = "/opt/llm/bin/python"                   # (app.py: the language-model entries' environment)
LLM = {"lm_nanogpt", "lm_megatron", "sft_trl"}


def entry_python(name):
    return LLM_PY if name in LLM and os.path.exists(LLM_PY) else PY


SMOKE = "preflight,hostcheck,copy,micro,gds,kernels,kernels_cached,nvdec,zoo_small"
PROBE = "preflight,hostcheck,gds,stage_probe"
FULL = "preflight,hostcheck,stage_all,micro,gds,kernels,kernels_cached,nvdec,zoo_all,zoo_remote"
ZOO_BOX = int(os.environ.get("RUNBOOK_ZOO_BOX", "420"))   # seconds per zoo entry (and repeat)
REPEATS = int(os.environ.get("RUNBOOK_REPEATS", "1"))      # each zoo entry runs this many times (noise)
SWEEP_ROOTS = ["datasets/in500/train/folder", "datasets/zoo/in500-index", "datasets/zoo/in500-cls-primed3",
               "datasets/zoo/lerobot", "datasets/zoo/pusht-frames", "datasets/zoo/coco-wds", "datasets/zoo/coco-wds-baked"]
SWEEP_STEPS = "preflight,hostcheck,stage_sweep,kernels_cached,zoo_sweep"
TRAIN_ROOTS = ["datasets/in500/train/folder", "datasets/zoo/in500-index", "datasets/zoo/in500-cls-primed3"]
TRAIN_STEPS = "preflight,hostcheck,stage_train,kernels_cached,train"
A100 = ("preflight,hostcheck,stage_all,micro,gds,kernels,kernels_cached,nvdec,zoo_all,kernels_ptx,zoo_remote,train")
ZOO_STEPS = "preflight,hostcheck,stage_all,kernels_cached,zoo_full"   # every zoo entry, the full comparison
TRIAL_STEPS = "preflight,hostcheck,stage_entries,kernels_cached,zoo_full"   # the RUNBOOK_ENTRIES alone, and their data
SUBSET = ["datasets/zoo/lerobot", "datasets/zoo/pusht-frames", "datasets/wflw", "rwsa-upstream", "wflw-meta",
          "datasets/zoo/coco-wds", "datasets/zoo/coco-wds-baked", "datasets/k400/val320g05",
          "datasets/zoo/k400-g05-index", "datasets/k400/ingested/val320g05"]
ZOO_SMALL = {
    "lerobot_pusht": [f"{S}/datasets/zoo/lerobot/pusht", f"{S}/datasets/zoo/pusht-frames"],
    "landmarks_rwsa": [f"{S}/datasets/wflw/lance", f"{S}/datasets/wflw", f"{S}/rwsa-upstream",
                       f"{S}/wflw-meta/train.tsv", f"{S}/datasets/wflw/root"],
    "clip_wds": [f"{S}/datasets/zoo/coco-wds", f"{S}/datasets/zoo/coco-wds-baked"],
    "video_multiview": [f"{S}/datasets/k400/val320g05", f"{S}/datasets/zoo/k400-g05-index",
                        f"{S}/datasets/k400/ingested/val320g05"],
}


V = str(VOLS)                                    # the Volume itself (network store: the S3 stand-in)
sys.path.insert(0, ZOO)
import entries as _entries  # noqa: E402  (zoo/entries.py: the one list of entries and their arguments)

# (vlm_llamafactory needs a third environment, which the image does not have)
ZOO_ALL = {name: _entries.args(name, S) for name in _entries.ENTRIES if name != "vlm_llamafactory"}
if os.environ.get("RUNBOOK_ENTRIES"):   # (a comma list: run only these zoo entries, e.g. for a smoke test)
    ZOO_ALL = {n: ZOO_ALL[n] for n in os.environ["RUNBOOK_ENTRIES"].split(",")}
ZOO_REMOTE = {   # read straight from the Volume (no local copy)
    "clip_wds": [f"{V}/datasets/zoo/coco-wds", f"{V}/datasets/zoo/coco-wds-baked"],
    "video_multiview": [f"{V}/datasets/k400/val320g05", f"{V}/datasets/zoo/k400-g05-index", f"{V}/datasets/k400/ingested/val320g05"],
    "asr_lhotse": [f"{V}/datasets/librispeech/lance-train-clean-100", f"{S}/datasets/librispeech"],
    "lerobot_pusht": [f"{V}/datasets/zoo/lerobot/pusht", f"{V}/datasets/zoo/pusht-frames"],
}
SWEEP = ["image_cls_timm", "lerobot_pusht", "clip_wds"]   # CPU-bound entries: rate vs cores
# GPU-kernel-heavy entries: shipped baseline PTX (driver JIT) vs native cubins (the zoo_all rows of the same container)
PTX_ENTRIES = ["clip_wds", "image_cls_timm", "detection_yolo", "medical_monai", "landmarks_rwsa", "flow_raft", "ava256"]


def _done():
    """What this run already recorded (Modal restarts a preempted container with the same input = the same run id):
    finished steps, (tag, entry, rep) zoo rows and train configs. Staging steps always re-run (local disk is new)."""
    steps, zoo, train = set(), set(), set()
    f = OUT / "results.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["step"] == "step_done":
                steps.add(r["name"])
            elif r.get("profiles") is not None and r.get("rc") == 0:
                zoo.add((r["step"], r["entry"], r.get("rep", 0)))
            elif r.get("results") is not None and r.get("rc") == 0:
                train.add((r["arch"], r["res"], r["batch"]))
    return steps, zoo, train


DONE_STEPS, DONE_ZOO, DONE_TRAIN = _done()


def record(step, **kw):
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(dict(step=step, t=time.strftime("%H:%M:%S"), **kw), default=str) + "\n")
    print(f"[{step}] " + json.dumps(kw, default=str)[:400], flush=True)


def sh(cmd, step, timeout, env=None, log_name=None):
    """Run cmd (list) with a time box, log to <log_name>.log; returns (rc, seconds, tail)."""
    log = OUT / f"{log_name or step}.log"
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write(f"$ {' '.join(map(str, cmd))}\n")
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout,
                                env=dict(os.environ, **(env or {})), cwd=os.path.dirname(ZOO)).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    dt = time.time() - t0
    tail = log.read_text(errors="replace")[-3000:]
    return rc, dt, tail


def py(code, step, timeout, **kw):
    return sh([PY, "-c", textwrap.dedent(code)], step, timeout, **kw)


def step_preflight():
    q = "name,driver_version,pcie.link.gen.max,pcie.link.gen.gpucurrent,pcie.link.width.max,memory.total,clocks.max.sm"
    info = {}
    for k, cmd in {"smi": ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                   "uname": ["uname", "-a"], "nproc": ["nproc"],
                   "cuvid": ["sh", "-c", "ldconfig -p | grep -iE 'nvcuvid|nvidia-encode|libcuda.so|nvjpeg' ; "
                                         "find / -xdev -name 'libnvcuvid*' 2>/dev/null | head"],
                   "cgroup": ["sh", "-c", "for f in cpu.max memory.max memory.high memory.current; do "
                                          "echo $f $(cat /sys/fs/cgroup/$f 2>&1); done"],
                   "meminfo": ["sh", "-c", "head -5 /proc/meminfo"],
                   "cpu": ["sh", "-c", "grep -m1 'model name' /proc/cpuinfo; lscpu | grep -E 'NUMA|Socket|Thread|Core'"],
                   "dmesg": ["sh", "-c", "dmesg 2>&1 | head -3"],
                   "df": ["df", "-h", "/", "/vol"],
                   "limits_env": ["sh", "-c", "env | grep -iE '^(MODAL_|OMP_|MKL_|OPENBLAS_|NVIDIA_|CUDA_)' | grep -viE 'token|secret|key' | sort"],
                   "proc_cgroup": ["sh", "-c", "cat /proc/self/cgroup; ls /sys/fs/cgroup 2>&1 | head -30; "
                                   "grep -E 'Cpus_allowed_list|VmRSS' /proc/self/status"],
                   "py_cpus": [PY, "-c", "import os; print(os.cpu_count(), len(os.sched_getaffinity(0)), "
                               "getattr(os, 'process_cpu_count', lambda: None)())"]}.items():
        r = subprocess.run(cmd, capture_output=True, text=True)
        info[k] = (r.stdout + r.stderr).strip()
    subprocess.run(["sh", "-c", f"nvidia-smi -q > {OUT}/nvidia-smi-q.txt 2>&1"])
    info["affinity"] = len(os.sched_getaffinity(0))
    info["caps"] = os.environ.get("NVIDIA_DRIVER_CAPABILITIES")
    rc, dt, tail = py("""
        import torch, forebay
        from forebay import _forebay, _nvjpeg_path, _nvcomp_path
        print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
        print("forebay cuda", getattr(_forebay, "HAS_CUDA", None), "cc", _forebay.cuda_compute_capability(0))
        print("nvjpeg", _nvjpeg_path(), "nvcomp", _nvcomp_path())
        """, "preflight", 300)
    record("preflight", rc=rc, s=round(dt, 1), py=tail[-800:], **info)
    if rc != 0:
        record("ABORT", why="preflight python failed")
        sys.exit(2)


PACKED = ["datasets/wflw", "datasets/k400/val320g05", "datasets/zoo/coco", "datasets/zoo/yolo-lvis",
          "datasets/medical/Task09_Spleen", "datasets/body/w7", "datasets/zoo/av2", "datasets/in500/train/folder",
          "datasets/flow/sintel", "datasets/librispeech/LibriSpeech/train-clean-100", "datasets/zoo/t2v_wan",
          "mediabatch/kohya-ss_musubi-tuner", "datasets/wildrgbd/cellphone/scenes", "vggt-upstream", "dinov2-upstream"]
PLAIN = ["datasets/zoo/lerobot", "datasets/zoo/pusht-frames", "rwsa-upstream", "wflw-meta", "datasets/zoo/coco-wds",
         "datasets/zoo/coco-wds-baked", "datasets/zoo/k400-g05-index", "datasets/k400/ingested/val320g05",
         "datasets/zoo/in500-index", "datasets/zoo/av2-index", "datasets/zoo/ava256", "datasets/zoo/ava256-index",
         "datasets/zoo/spleen-m5", "datasets/zoo/mnist", "datasets/zoo/tinystories-gpt2", "datasets/zoo/tldr",
         "datasets/zoo/tldr-gpt2", "datasets/zoo/lvis", "datasets/zoo/lvis-val2017",
         "datasets/zoo/kohya-lvis", "roofline-sintel", "datasets/zoo/lvis-val2017-baked", "datasets/zoo/kohya-lvis-baked",
         "datasets/zoo/yolo-lvis-baked", "datasets/zoo/ava256-baked",
         "datasets/librispeech/lance-train-clean-100", "datasets/librispeech/lhotse-manifests",
         "datasets/zoo/in500-cls-primed3", "datasets/zoo/in500-ml-primed3", "datasets/zoo/sintel-raft-primed2",
         "datasets/lance-recipes", "datasets/zoo/s2v_talkverse6", "datasets/zoo/s2v_talkverse6-primed", "datasets/zoo/av2-primed",
         "datasets/zoo/in500-dino-primed", "datasets/zoo/wildrgbd", "ext/TalkVerse", "sota/raft", "sota/ava-256"]


def stage(roots, threads=32):
    """Volume -> container disk: packed roots (many files) as parallel tar-shard extracts, the others as parallel
    per-file copies. Records per-root GB/s; links S to the local copy."""
    from concurrent.futures import ThreadPoolExecutor
    LOCAL.mkdir(parents=True, exist_ok=True)
    tot_b, t_all = 0, time.time()
    for rel in roots:
        t0 = time.time()
        key = rel.replace("/", "__")
        ix = pathlib.Path(ROOT + "/vol/packs") / key / "index.json"
        if rel in PACKED and ix.exists():
            parts = json.loads(ix.read_text())["parts"]

            def one(part):
                r = subprocess.run(["tar", "-xf", ROOT + "/vol/" + part["part"], "-C", str(LOCAL)],
                                   capture_output=True, text=True)
                return part["bytes"] if r.returncode == 0 else -1
            with ThreadPoolExecutor(min(threads, len(parts))) as ex:
                got = list(ex.map(one, parts))
            how, b, bad = "packs", sum(x for x in got if x > 0), sum(x < 0 for x in got)
        else:
            src = VOLS / rel
            if not src.exists():
                record("stage", root=rel, missing=True)
                continue
            fs = [pathlib.Path(d) / n for d, _, ns in os.walk(src) for n in ns]

            def cp(f):
                dst = LOCAL / f.relative_to(VOLS)
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copyfile(f, dst)
                    return dst.stat().st_size
                except OSError:
                    return -1
            with ThreadPoolExecutor(threads) as ex:
                got = list(ex.map(cp, fs))
            how, b, bad = "files", sum(x for x in got if x > 0), sum(x < 0 for x in got)
        dt = time.time() - t0
        tot_b += b
        record("stage", root=rel, how=how, gb=round(b / 1e9, 3), s=round(dt, 1), gbps=round(b / 1e9 / max(dt, 1e-3), 3),
               failed=bad)
    link()
    dt = time.time() - t_all
    record("stage_total", gb=round(tot_b / 1e9, 2), s=round(dt, 1), gbps=round(tot_b / 1e9 / max(dt, 1e-3), 3))


def entry_roots():
    """The roots the chosen entries' arguments name: a root itself, one above it or one below it."""
    want = [os.path.relpath(a, S) for args in ZOO_ALL.values() for a in args if a.startswith(S + "/")]
    return [r for r in PACKED + PLAIN if any((r + "/").startswith(w + "/") or (w + "/").startswith(r + "/") for w in want)]


def step_copy():
    stage(SUBSET)


def step_stage_probe():
    stage(["datasets/wflw", "datasets/k400/val320g05", "datasets/zoo/coco-wds-baked", "datasets/zoo/k400-g05-index"])


def step_hostcheck():
    rc, dt, tail = py("""
        import json, os
        import forebay.host as h
        print("HOST", json.dumps(dict(cores=h.cores(), ram_gb=round(h.available_ram_bytes() / 1e9, 1),
              affinity=len(os.sched_getaffinity(0)), cpu_count=os.cpu_count(), env_cores=os.environ.get("BENCH_CORES"),
              env_ram=os.environ.get("BENCH_RAM_GB"))))
        """, "hostcheck", 120)
    record("hostcheck", rc=rc, out=[l for l in tail.splitlines() if l.startswith("HOST")] or tail[-800:])


def link():
    p = pathlib.Path(S)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.symlink_to(LOCAL if LOCAL.exists() else VOLS)
    # (reference loaders find their upstream clones under ~/.cache/claude-scratch; the container's home is /root)
    home = pathlib.Path(os.path.expanduser("~/.cache/claude-scratch"))
    if not ROOT and home != p and not home.exists():
        home.parent.mkdir(parents=True, exist_ok=True)
        home.symlink_to(p)


def step_micro():
    link()
    rc, dt, tail = py("""
        import json, time, torch
        out = {}
        n = 256 << 20
        for name, pin in (("pinned", True), ("pageable", False)):
            h = torch.empty(n, dtype=torch.uint8, pin_memory=pin); d = torch.empty(n, dtype=torch.uint8, device="cuda")
            d.copy_(h, non_blocking=True); torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(20): d.copy_(h, non_blocking=True)
            torch.cuda.synchronize(); out[f"h2d_{name}_gbps"] = round(20 * n / 1e9 / (time.perf_counter() - t), 2)
            t = time.perf_counter()
            for _ in range(20): h.copy_(d, non_blocking=True)
            torch.cuda.synchronize(); out[f"d2h_{name}_gbps"] = round(20 * n / 1e9 / (time.perf_counter() - t), 2)
        print("MICRO", json.dumps(out))
        """, "micro", 300)
    record("micro_pcie", rc=rc, s=round(dt, 1), out=[l for l in tail.splitlines() if l.startswith("MICRO")])
    # real cores granted: aggregate rate of k busy processes
    rc, dt, tail = py("""
        import hashlib, json, os, time
        from multiprocessing import Pool
        def work(_):
            b = b"x" * (1 << 20); t = time.perf_counter(); n = 0
            while time.perf_counter() - t < 3.0:
                hashlib.sha256(b).digest(); n += 1
            return n / 3.0
        res = {}
        top = os.cpu_count()
        for k in sorted({1, 2, 4, 8, 12, 16, top // 2, top}):
            if k < 1 or k > top: continue
            with Pool(k) as p: res[k] = round(sum(p.map(work, range(k))))
        print("CORES", json.dumps(res))
        """, "micro", 300)
    record("micro_cores", rc=rc, s=round(dt, 1), out=[l for l in tail.splitlines() if l.startswith("CORES")])
    rc, dt, tail = sh(["fio", "--name=seq", f"--directory={ROOT}/local", "--rw=read", "--bs=1M", "--size=2G", "--direct=1",
                       "--output-format=terse", "--terse-version=3"], "micro", 180)
    f = tail.strip().splitlines()[-1].split(";") if tail.strip() else []
    record("micro_disk", target="/local", rc=rc, read_kBps=f[6] if len(f) > 6 else None)


def step_gds():
    """GPUDirect Storage: is nvidia-fs there (real GDS) or does cuFile run in compat mode (POSIX + bounce buffer)?
    Then local disk -> GPU (cuFile / kvikio) vs local disk -> pinned host -> GPU, 2 GB, cold-ish (O_DIRECT write)."""
    r = subprocess.run(["sh", "-c", "ls -la /dev/nvidia-fs* 2>&1; cat /proc/driver/nvidia-fs/stats 2>&1 | head -5; "
                        "ls /etc/cufile.json 2>&1; ls /dev | grep -i nvme 2>&1; cat /proc/mounts | grep -E ' / |/local' "],
                       capture_output=True, text=True)
    record("gds_env", out=(r.stdout + r.stderr)[-1500:])
    rc, dt, tail = py(f"""
        import json, os, time
        out = {{}}
        import cupy, kvikio, kvikio.defaults as D
        for k in ("compat_mode", "is_compat_mode_preferred"):
            f = getattr(D, k, None)
            if f is not None:
                try: out[k] = str(f())
                except Exception as e: out[k] = repr(e)[:200]
        try:
            p = kvikio.DriverProperties(); out["driver"] = dict(is_gds_available=p.is_gds_available,
                major=p.major_version, minor=p.minor_version)
        except Exception as e:
            out["driver"] = repr(e)[:300]
        path, n = "{ROOT}/local/gds.bin", 2 << 30
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT); b = os.urandom(64 << 20)
            for _ in range(n // len(b)): os.write(fd, b)
            os.fsync(fd); os.close(fd)
        d = cupy.empty(n, dtype=cupy.uint8)
        for rep in range(2):
            t = time.perf_counter()
            with kvikio.CuFile(path, "r") as f: got = f.read(d)
            cupy.cuda.runtime.deviceSynchronize(); out[f"cufile_gbps_{{rep}}"] = round(got / 1e9 / (time.perf_counter() - t), 2)
        import torch
        h = torch.empty(n, dtype=torch.uint8, pin_memory=True); g = torch.empty(n, dtype=torch.uint8, device="cuda")
        for rep in range(2):
            t = time.perf_counter()
            with open(path, "rb", buffering=0) as f: f.readinto(memoryview(h.numpy()))
            g.copy_(h, non_blocking=True); torch.cuda.synchronize()
            out[f"posix_pinned_gbps_{{rep}}"] = round(n / 1e9 / (time.perf_counter() - t), 2)
        print("GDS", json.dumps(out))
        """, "gds", 600)
    record("gds", rc=rc, s=round(dt, 1), out=[l for l in tail.splitlines() if l.startswith("GDS")] or tail[-1500:])


def kernels(step, cached):
    d = ROOT + ("/vol/kernels-cache" if cached else "/local/kernels-fresh")
    if not cached and os.path.isdir(d):
        shutil.rmtree(d)
    rc, dt, tail = py(f"""
        import json, time
        import forebay.kernels as K
        K.cache({d!r})
        t = time.perf_counter(); r = K.ensure_compiled(0); s = time.perf_counter() - t
        from collections import Counter
        print("KERN", json.dumps(dict(s=round(s, 1), n=len(r), kinds=Counter(v if v in ("cached", "compiled", "ptx") else
              "other" for v in r.values()), bad={{k: v for k, v in r.items() if v not in ("cached", "compiled")}})))
        """, step, 1200)
    record(step, rc=rc, s=round(dt, 1), out=[l[:1500] for l in tail.splitlines() if l.startswith("KERN")] or tail[-800:])
    if not cached and rc == 0:                    # seed the persistent cache for the next runs
        subprocess.run(["sh", "-c", f"mkdir -p {ROOT}/vol/kernels-cache && cp -an {d}/. {ROOT}/vol/kernels-cache/"])


def step_nvdec():
    link()
    rc, dt, tail = py(f"""
        import dataclasses, json, subprocess, threading, time
        import forebay as fb
        from forebay.tuning import measure
        ds = fb.Dataset("{S}/datasets/k400/ingested/val320g05")
        util = []
        stop = threading.Event()
        def smi():
            while not stop.is_set():
                r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.decoder,utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.strip()
                util.append(r); time.sleep(0.5)
        th = threading.Thread(target=smi, daemon=True); th.start()
        for sessions in (1, 2, 3, 5, 8):
            p = fb.Pipeline(fb.Plan(ds, global_batch_size=8, units=fb.Clips(frames=16, stride=4)), fb.Video()).transform(fb.Resize((224, 224)))
            p = p.to_torch("cuda:0", tuning=fb.Tuning(video=fb.tuning.Video(sessions=sessions)))
            r = measure(p, None, batches=30, warmup=5)[0]
            print("NVDEC", json.dumps(dict(sessions=sessions, clips_s=round(r, 1), util=util[-6:])), flush=True)
        stop.set()
        """, "nvdec", 900)
    record("nvdec", rc=rc, s=round(dt, 1), out=[l for l in tail.splitlines() if l.startswith("NVDEC")] or tail[-1500:])


def step_zoo(entries, box_s, tag="zoo", extra_env=None):
    link()
    env = {"ZOO_PROFILE_ONLY": "1", "TRITON_CACHE_DIR": ROOT + "/vol/triton-cache", **(extra_env or {})}
    for rep in range(REPEATS):
        for name, args in entries.items():
            if (tag, name, rep) in DONE_ZOO:
                continue
            log_name = f"{tag}-{name}" + (f"-r{rep}" if REPEATS > 1 else "")
            rc, dt, tail = sh([entry_python(name), "-u", f"{ZOO}/{name}/bench.py", *args], tag, box_s, env=env, log_name=log_name)
            log = (OUT / f"{log_name}.log").read_text(errors="replace")
            prof = [json.loads(l[len("ZOOPROFILE "):]) for l in log.splitlines() if l.startswith("ZOOPROFILE ")]
            keep = [l[:300] for l in tail.splitlines() if l.lstrip().startswith(("profile", "resources", "explain"))][-10:]
            record(tag, entry=name, rep=rep, cores=os.environ.get("BENCH_CORES"), rc=rc, s=round(dt, 1),
                   profiles=prof, lines=keep if prof else tail[-1500:])


ZOO_FULL_BOX = int(os.environ.get("RUNBOOK_ZOO_FULL_BOX", "2400"))   # seconds per entry: original loader's sweep + 3 forebay rows


def unprime():
    """Drop the staged primes that RUNBOOK_REPRIME names (paths under the data root), so that their benches prime on this
    machine: priming measures the machine to choose an image format."""
    for rel in filter(None, os.environ.get("RUNBOOK_REPRIME", "").split(",")):
        d = (LOCAL / rel).resolve()
        if LOCAL.resolve() not in d.parents:
            raise ValueError(f"RUNBOOK_REPRIME: {rel} is not under {LOCAL}")
        if d.exists():
            shutil.rmtree(d)
        record("unprime", root=rel)


def step_zoo_full(box_s):
    """Every zoo entry's full bench.py: the original loader at its best workers, forebay as-is, primed and (where the
    entry tunes) primed + tuned, each with the compare's runs, memory and first batch (ZOOBENCH lines). Primes that
    were uploaded are reused; the others are made on this machine (their time is in the log)."""
    link()
    unprime()
    env = {"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache", "ZOO_WORKERS_OUT": str(OUT),
           "ZOO_QUICK": os.environ.get("RUNBOOK_QUICK", "0")}
    for rep_ in range(REPEATS):
        for name, args in ZOO_ALL.items():
            if ("full", name, rep_) in DONE_ZOO:
                continue
            log_name = f"full-{name}" + (f"-r{rep_}" if REPEATS > 1 else "")
            rc, dt, tail = sh([entry_python(name), "-u", f"{ZOO}/{name}/bench.py", *args], "full", box_s, env=env, log_name=log_name)
            log = (OUT / f"{log_name}.log").read_text(errors="replace")
            bench = [json.loads(l[len("ZOOBENCH "):]) for l in log.splitlines() if l.startswith("ZOOBENCH ")]
            prof = [json.loads(l[len("ZOOPROFILE "):]) for l in log.splitlines() if l.startswith("ZOOPROFILE ")]
            record("full", entry=name, rep=rep_, rc=rc, s=round(dt, 1), bench=bench, profiles=prof,
                   lines=[] if bench else tail[-1500:])


def step_zoo_sweep(box_s):
    """This container's core level (the app launches one container per level with cpu=(k, k))."""
    step_zoo({e: ZOO_ALL[e] for e in SWEEP}, box_s, tag=f"cores{os.environ.get('BENCH_CORES', '')}")


MULTIGPU_STEPS = "preflight,hostcheck,stage_train,kernels_cached,multigpu"
# (name, multigpu.py arguments): the loader alone over 1 and 2 GPUs (two processes, one process driving both, two
# simulated machines with half the cores each), then ResNet-18 steps under NCCL DDP and the simulated machines'
# coupled estimate, the torch DataLoader under the same DDP, and the primed dataset.
MULTIGPU = [
    ("load-k1g1", ["--nodes", "1", "--gpus-per-node", "1"]),
    ("load-k1g2-procs", ["--nodes", "1", "--gpus-per-node", "2"]),
    ("load-k1g2-devices", ["--nodes", "1", "--gpus-per-node", "2", "--mode", "devices"]),
    ("load-k2g1", ["--nodes", "2", "--gpus-per-node", "1"]),
    ("r18-k1g1", ["--nodes", "1", "--gpus-per-node", "1", "--arch", "resnet18"]),
    ("r18-k1g2-ddp", ["--nodes", "1", "--gpus-per-node", "2", "--arch", "resnet18", "--sync", "ddp"]),
    ("r18-k2g1-none", ["--nodes", "2", "--gpus-per-node", "1", "--arch", "resnet18"]),
    ("r18-k1g2-ddp-torch", ["--nodes", "1", "--gpus-per-node", "2", "--arch", "resnet18", "--sync", "ddp",
                            "--loader", "torch"]),
    ("r18-k1g2-ddp-primed", ["--nodes", "1", "--gpus-per-node", "2", "--arch", "resnet18", "--sync", "ddp",
                             "--loader", "forebay_primed"]),
]


# The loader alone at the container's core budget split ways: is one process at half the cores half as fast, do
# two processes share the cores worse than one, and does pinning each to its own CPUs change that?
MULTIGPU_SPLIT_STEPS = "preflight,hostcheck,stage_train,kernels_cached,multigpu_split"
MULTIGPU_SPLIT = [
    ("load-k1g1", ["--nodes", "1", "--gpus-per-node", "1"]),
    ("load-k1g1-half-pin", ["--nodes", "2", "--gpus-per-node", "1", "--gpu-ids", "0", "--pin", "--solo"]),
    ("load-k1g2-procs", ["--nodes", "1", "--gpus-per-node", "2"]),
    ("load-k1g2-procs-pin", ["--nodes", "1", "--gpus-per-node", "2", "--pin"]),
    ("load-k1g2-devices", ["--nodes", "1", "--gpus-per-node", "2", "--mode", "devices"]),
    ("load-k1g1-again", ["--nodes", "1", "--gpus-per-node", "1"]),
]


# A100 x4, 32 cores: cores per GPU (loader alone, 1/2/4 GPUs at 4 and 8 pinned cores each), ResNet-18 DDP scaling
# (forebay, primed, the torch DataLoader), one process per GPU against one driving all four, and forebay's own
# split of the cores (no stated cores, as under torchrun). Each GPU keeps a batch of 256.
MULTIGPU_A100_STEPS = "preflight,hostcheck,stage_train,kernels_cached,multigpu_a100"


def _mg_a100():
    out = []
    for g in (1, 2, 4):
        for cpg in (4, 8):
            out.append((f"load-g{g}-c{cpg}", ["--gpus-per-node", str(g), "--cores", str(g * cpg), "--pin",
                                              "--batch", str(256 * g)]))
    out.append(("load-g4-c8-devices", ["--gpus-per-node", "4", "--cores", "32", "--mode", "devices", "--batch", "1024"]))
    out.append(("load-g4-auto", ["--gpus-per-node", "4", "--auto-cores", "--batch", "1024"]))
    for loader in ("forebay", "forebay_primed", "torch"):
        for g in (1, 2, 4):
            out.append((f"r18-{loader}-g{g}", ["--gpus-per-node", str(g), "--cores", str(8 * g), "--pin",
                                               "--batch", str(256 * g), "--arch", "resnet18", "--loader", loader]
                        + (["--sync", "ddp"] if g > 1 else [])))
    return out


def step_multigpu_a100():
    sh(["lscpu"], "multigpu_a100", 30, log_name="lscpu")
    step_multigpu(configs=_mg_a100(), tag="multigpu_a100", batch=None)


# One A100, 32 cores, the loader alone with every "GPU" on GPU 0 (the loader barely uses it): one loader driving 4
# GPUs against four pinned loaders at half the machine (16 cores) and the whole of it (32), and at 28 cores (does
# headroom recover the per-core rate lost when all cores decode?). One loader at 8 cores is the per-core reference;
# four loaders at 32 cores repeat the A100 x4 run's 35.0k (does sharing one GPU change it?). Twice, alternating.
MULTIGPU_PROBE_STEPS = "preflight,hostcheck,stage_train,kernels_cached,multigpu_probe"


def _mg_probe():
    out = []
    for rep in (1, 2):
        out.append((f"g1-c8-r{rep}", ["--gpus-per-node", "1", "--cores", "8", "--pin", "--batch", "256"]))
        for cores in (16, 28, 32):
            g4 = ["--gpus-per-node", "4", "--gpu-ids", "0", "--cores", str(cores), "--pin", "--batch", "1024"]
            out.append((f"procs-g4-{cores}c-r{rep}", g4))
            out.append((f"devices-g4-{cores}c-r{rep}", g4 + ["--mode", "devices"]))
    return out


def step_multigpu_probe():
    step_multigpu(configs=_mg_probe(), tag="multigpu_probe", batch=None, steps="300")


def step_multigpu_split():
    sh(["lscpu"], "multigpu_split", 30, log_name="lscpu")
    step_multigpu(configs=MULTIGPU_SPLIT, tag="multigpu_split")


def step_multigpu(box_s=600, configs=None, tag="multigpu", batch="512", steps="80"):
    """bench/train/multigpu.py per MULTIGPU config on this container's GPUs (in500 at 160 px, global batch 512)."""
    link()
    data = ["--index", f"{S}/datasets/zoo/in500-index", "--folder", f"{S}/datasets/in500/train/folder",
            "--primed", f"{S}/datasets/zoo/in500-cls-primed3", "--res", "160", "--steps", steps] + (["--batch", batch] if batch else [])
    for name, args in configs or MULTIGPU:
        out = str(OUT / f"{tag}-{name}")
        rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/multigpu.py", "run", *data, *args,
                           "--out", out], tag, box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"},
                          log_name=f"{tag}-{name}")
        record(tag, name=name, rc=rc, s=round(dt, 1), lines=tail.splitlines()[-4:])


TRAIN = [("resnet18", 160, 1024), ("resnet18", 192, 1024), ("resnet50", 160, 512)]   # (arch, res, batch)


def step_train(box_s=900, configs=TRAIN, steps=100):
    """bench/train/contention.py per config: trainer alone, loader alone, joint, for forebay and torch."""
    link()
    for arch, res, batch in configs:
        if (arch, res, batch) in DONE_TRAIN:
            continue
        tag = f"train-{arch}-{res}"
        rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/contention.py",
                           "--index", f"{S}/datasets/zoo/in500-index", "--folder", f"{S}/datasets/in500/train/folder",
                           "--primed", f"{S}/datasets/zoo/in500-cls-primed3", "--loaders", "forebay,forebay_baked,torch",
                           "--arch", arch, "--res", str(res), "--batch", str(batch), "--steps", str(steps)],
                          "train", box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"}, log_name=tag)
        log = (OUT / f"{tag}.log").read_text(errors="replace")
        recs = [json.loads(l[len("TRAINBENCH "):]) for l in log.splitlines() if l.startswith("TRAINBENCH ")]
        record("train", arch=arch, res=res, batch=batch, rc=rc, s=round(dt, 1), results=recs,
               lines=[l for l in tail.splitlines() if "img/s" in l][-6:] if recs else tail[-1500:])


SATURATE_ROOTS = ["datasets/in500/train/folder", "datasets/zoo/in500-index", "datasets/zoo/in500-primed192"]
SATURATE_STEPS = "preflight,hostcheck,stage_saturate,kernels_cached,saturate"


def step_saturate(box_s=900, steps=200):
    """Can forebay keep ResNet-18 fed (ffcv-imagenet's step, batch 1024, 160 and 192 px)? contention.py for forebay
    reading the JPEGs in place and reading a prime_for copy (penstock manifests, the current wheel)."""
    link()
    # (in place and primed with the reads prime_for chose, then primed with block reads)
    for res, loaders, reads in ((160, "forebay,forebay_baked", None), (160, "forebay_baked", "blocks"),
                                (192, "forebay,forebay_baked", None), (192, "forebay_baked", "blocks")):
        tag = f"saturate-rn18-{res}" + (f"-{reads}" if reads else "")
        rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/contention.py",
                           "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-primed192",
                           "--loaders", loaders, "--arch", "resnet18", "--res", str(res),
                           "--batch", "1024", "--steps", str(steps)] + (["--reads", reads] if reads else []),
                          "saturate", box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"}, log_name=tag)
        log = (OUT / f"{tag}.log").read_text(errors="replace")
        recs = [json.loads(l[len("TRAINBENCH "):]) for l in log.splitlines() if l.startswith("TRAINBENCH ")]
        record("saturate", res=res, reads=reads, rc=rc, s=round(dt, 1), results=recs,
               lines=[l for l in tail.splitlines() if "img/s" in l][-6:] if recs else tail[-1500:])


def step_kernels_ptx(box_s):
    """Check the PTX mode really runs the embedded PTX (every built-in kernel KernelNotCached -> baseline), then the
    PTX_ENTRIES with BENCH_KERNELS=ptx (sitecustomize: forebay.kernels.cache(empty, compile=False))."""
    rc, dt, tail = py("""
        import json, collections
        import forebay.kernels as K
        r = K.ensure_compiled(0)
        print("PTXCHECK", json.dumps(dict(n=len(r), kinds=collections.Counter(v.split(":")[0] for v in r.values()))))
        """, "kernels_ptx", 300, env={"BENCH_KERNELS": "ptx"})
    record("kernels_ptx_check", rc=rc, out=[l for l in tail.splitlines() if l.startswith("PTXCHECK")] or tail[-800:])
    step_zoo({e: ZOO_ALL[e] for e in PTX_ENTRIES}, box_s, tag="ptx", extra_env={"BENCH_KERNELS": "ptx"})


LSWEEP_ROOTS = ["datasets/in500/train/folder", "datasets/zoo/in500-index", "datasets/zoo/in500-cls-primed3"]
LSWEEP_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,loader_sweep"
FILES_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,file_reads,loader_trace"
BLOCKS_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,block_sweep"
HW_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,hw_sweep"
ENGINE_STEPS = "preflight,hostcheck,stage_engine,engine_bench"
GPUALONE_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,gpu_alone"
YCC_STEPS = "preflight,ycc_bench"
SPLIT_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,split_sweep"
TRAINBEST_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,train_best"
TRAINFIX_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,train_fix"
CLOSEOUT_STEPS = "preflight,hostcheck,stage_lsweep,kernels_cached,closeout"


def step_closeout(box_s=300):
    """Training contention with uploads issued ahead on helper threads (prefetch default 2): rn18@160 CPU decode
    (prefetch default vs 0), rn18@160 engine share 0.3, rn50@160 CPU decode; 4 joint steps profiled."""
    link()
    runs = [("resnet18", 160, 1024, "cpu", None)]
    for arch, res, batch, jpeg, pf in runs:
        tag = f"closeout-{arch}-{res}-{jpeg}-pf{'auto' if pf is None else pf}"
        cmd = [PY, "-u", "/home/psnape/git/forebay/bench/train/contention.py",
               "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
               "--loaders", "forebay_baked", "--threads", "16", "--jpeg", jpeg, "--jpeg-share", "0.3", "--profile", "4",
               "--arch", arch, "--res", str(res), "--batch", str(batch), "--steps", "50", "--warmup", "8"]
        if pf is not None:
            cmd += ["--prefetch", str(pf)]
        rc, dt, tail = sh(cmd, "closeout", box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"}, log_name=tag)
        log = (OUT / f"{tag}.log").read_text(errors="replace")
        recs = [json.loads(l[len("TRAINBENCH "):]) for l in log.splitlines() if l.startswith("TRAINBENCH ")]
        record("train", tag=tag, arch=arch, res=res, batch=batch, rc=rc, s=round(dt, 1), results=recs,
               lines=[] if recs else tail[-1500:])


def step_train_fix(box_s=420):
    """Training contention levers at the best loader settings (prime + block reads, 16 threads, CPU decode): resize on
    the GPU vs on the CPU (finished pixels uploaded once), trainer on the default vs a high-priority stream; 5 joint
    steps profiled (CUPTI: forebay's kernels and copies per step)."""
    link()
    for arch, res, batch in (("resnet18", 160, 1024), ("resnet50", 160, 512)):
        for resize in ("gpu", "cpu"):
            for prio in (None, -3):
                tag = f"trainfix-{arch}-{res}-{resize}-{'hi' if prio else 'def'}"
                cmd = [PY, "-u", "/home/psnape/git/forebay/bench/train/contention.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                       "--loaders", "forebay_baked", "--threads", "16", "--resize", resize, "--profile", "5",
                       "--arch", arch, "--res", str(res), "--batch", str(batch), "--steps", "60", "--warmup", "10"]
                if prio is not None:
                    cmd += ["--trainer-priority", str(prio)]
                rc, dt, tail = sh(cmd, "train_fix", box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"},
                                  log_name=tag)
                log = (OUT / f"{tag}.log").read_text(errors="replace")
                recs = [json.loads(l[len("TRAINBENCH "):]) for l in log.splitlines() if l.startswith("TRAINBENCH ")]
                record("train", tag=tag, arch=arch, res=res, batch=batch, rc=rc, s=round(dt, 1), results=recs,
                       lines=[] if recs else tail[-1500:])


def step_train_best(box_s=600):
    """Training contention at the best loader settings (prime + block reads, 16 threads; CPU only vs the JPEG engine at
    share 0.3) on the TRAIN configs: each run measures its own trainer-alone baseline."""
    link()
    for arch, res, batch in TRAIN:
        for jpeg, share in (("cpu", 0.25), ("hardware", 0.3)):
            tag = f"trainbest-{arch}-{res}-{jpeg}"
            rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/contention.py",
                               "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                               "--loaders", "forebay_baked", "--threads", "16", "--jpeg", jpeg, "--jpeg-share", str(share),
                               "--arch", arch, "--res", str(res), "--batch", str(batch), "--steps", "100"],
                              "train_best", box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"}, log_name=tag)
            log = (OUT / f"{tag}.log").read_text(errors="replace")
            recs = [json.loads(l[len("TRAINBENCH "):]) for l in log.splitlines() if l.startswith("TRAINBENCH ")]
            record("train", tag=tag, arch=arch, res=res, batch=batch, rc=rc, s=round(dt, 1), results=recs,
                   lines=[l for l in tail.splitlines() if "img/s" in l][-4:] if recs else tail[-1500:])


def step_split_sweep(box_s=480):
    """CPU decode + the JPEG engine together: jpeg_share 0.30 / 0.35 / 0.40 at 12 and 16 CPU threads vs CPU alone."""
    link()
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/loader_sweep.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                       "--reads", "auto", "--threads", "16", "--gpu-jpeg-threads", "0",
                       "--hw-threads", "12,16", "--hw-shares", "0.3,0.35,0.4", "--chunks", "",
                       "--reps", "2", "--steps", "30", "--warmup", "8"], "split_sweep", box_s,
                      env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"})
    log = (OUT / "split_sweep.log").read_text(errors="replace")
    recs = [json.loads(l[len("LOADERSWEEP "):]) for l in log.splitlines() if l.startswith("LOADERSWEEP ")]
    record("split_sweep", rc=rc, s=round(dt, 1), runs=recs, lines=[] if recs else tail[-1500:])


def step_ycc_bench():
    """JPEG planes -> RGB three ways (per-image launches / one batched launch / sampled by the crop kernel)."""
    runs = []
    for b in (256, 1024):
        rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/ycc_kernels_bench.py", str(b)], "ycc_bench", 300)
        line = next((l for l in tail.splitlines() if l.startswith("YCCBENCH ")), None)
        runs.append(json.loads(line[len("YCCBENCH "):]) if line else dict(batch=b, rc=rc, error=tail[-600:]))
    record("ycc_bench", out=runs)


def _span_summary(path):
    import collections
    ev = json.load(open(path))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    names = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
    xs = [e for e in ev if e.get("ph") == "X"]
    wall = (max(e["ts"] + e["dur"] for e in xs) - min(e["ts"] for e in xs)) / 1e6
    tot, cnt, thr = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for e in xs:
        k = (names.get(e["tid"], "?"), e["name"])
        tot[k] += e["dur"]
        cnt[k] += 1
        thr[k[0]].add(e["tid"])
    return dict(wall_s=round(wall, 3), threads={k: len(v) for k, v in thr.items()},
                top=[(k[0], k[1], round(v / 1e6, 3), cnt[k]) for k, v in tot.most_common(14)])


def step_gpu_alone():
    """(a) the JPEG engine alone on the primed dataset's own JPEGs; (b) forebay with every image to the engine
    (jpeg_share=1.0) at 2 / 4 / 8 CPU threads, traced: what the pipeline costs on top of decode."""
    link()
    out = ROOT + "/local/bakejpg"
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/extract_bake_jpegs.py",
                       f"{S}/datasets/zoo/in500-cls-primed3", out, "--n", "2048"], "gpu_alone", 300)
    record("extract", rc=rc, s=round(dt, 1), out=tail[-200:])
    exe = ROOT + "/local/nvjpeg_batch_bench"
    shutil.copy("/bench/nvjpeg_batch_bench", exe)
    os.chmod(exe, 0o755)
    nv = (subprocess.run([PY, "-c", "from forebay import _nvjpeg_path; print(_nvjpeg_path() or '-')"],
                         capture_output=True, text=True).stdout.strip().splitlines() or ["-"])[-1]
    runs = []
    for batch in (64, 128):
        for workers in (2, 4):
            r = subprocess.run([exe, nv, out, "1", str(batch), str(workers), "3"], capture_output=True, text=True,
                               timeout=60)
            line = next((l for l in r.stdout.splitlines() if l.startswith("ENGINEBENCH ")), None)
            runs.append(json.loads(line[len("ENGINEBENCH "):]) if line else dict(batch=batch, workers=workers,
                                                                                  error=(r.stderr or r.stdout)[-300:]))
            print("ENGINE", json.dumps(runs[-1]), flush=True)
    record("engine_bench", runs=runs)
    tdir = OUT / "traces"
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/loader_sweep.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                       "--skip-asis", "--gpu-jpeg-threads", "0", "--hw-threads", "2,4,8", "--hw-shares", "1.0",
                       "--reps", "1", "--steps", "30", "--warmup", "8", "--trace", str(tdir)], "gpu_alone_fb", 400,
                      env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"})
    log = (OUT / "gpu_alone_fb.log").read_text(errors="replace")
    recs = [json.loads(l[len("LOADERSWEEP "):]) for l in log.splitlines() if l.startswith("LOADERSWEEP ")]
    spans = {}
    for f in sorted(tdir.glob("*.json")):
        spans[f.name] = _span_summary(f)
        f.unlink()
    record("gpu_alone_fb", rc=rc, s=round(dt, 1), runs=recs, spans=spans, lines=[] if recs else tail[-1500:])


def step_engine_bench():
    """Is the JPEG engine limited per image or per pixel? The same 1,536 in500 cells (256^2) as singles and as
    2x2 / 4x4 / 8x8 tiles, decoded by forebay_gpu's BatchDecoder (examples/nvjpeg_batch_bench)."""
    link()
    tiles = ROOT + "/local/tiles"
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/make_tiles.py",
                       f"{S}/datasets/in500/train/folder", tiles, "--n", "1536", "--ks", "1,2,4,8"], "engine_bench", 400)
    record("make_tiles", rc=rc, s=round(dt, 1), out=tail[-400:])
    exe = ROOT + "/local/nvjpeg_batch_bench"
    shutil.copy("/bench/nvjpeg_batch_bench", exe)
    os.chmod(exe, 0o755)
    nv = subprocess.run([PY, "-c", "from forebay import _nvjpeg_path; print(_nvjpeg_path() or '-')"],
                        capture_output=True, text=True).stdout.strip().splitlines()[-1:] or ["-"]
    nv = nv[0]
    record("engine_lib", path=nv)
    runs = []
    for k in (1, 2, 4, 8):
        for batch in (32, 128):
            for workers in (1, 2, 4):
                r = subprocess.run([exe, nv, f"{tiles}/k{k}", str(k * k), str(batch), str(workers), "3"],
                                   capture_output=True, text=True, timeout=60)
                line = next((l for l in r.stdout.splitlines() if l.startswith("ENGINEBENCH ")), None)
                runs.append(json.loads(line[len("ENGINEBENCH "):]) if line else
                            dict(k=k, batch=batch, workers=workers, error=(r.stderr or r.stdout)[-300:]))
                print("ENGINE", json.dumps(runs[-1]), flush=True)
    record("engine_bench", runs=runs)


def step_hw_sweep(box_s=420):
    """jpeg=fb.On.HARDWARE (the A100 JPEG engine + CPU threads) vs CPU decode, and decode_chunk at high thread counts."""
    link()
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/loader_sweep.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                       "--reads", "auto", "--threads", "16,24", "--gpu-jpeg-threads", "0",
                       "--hw-threads", "16,24", "--hw-shares", "0.25,0.4", "--chunks", "",
                       "--reps", "2", "--steps", "30", "--warmup", "8"], "hw_sweep", box_s,
                      env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"})
    log = (OUT / "hw_sweep.log").read_text(errors="replace")
    recs = [json.loads(l[len("LOADERSWEEP "):]) for l in log.splitlines() if l.startswith("LOADERSWEEP ")]
    record("hw_sweep", rc=rc, s=round(dt, 1), runs=recs, lines=[] if recs else tail[-1500:])


def step_block_sweep(box_s=600):
    """The primed dataset read item by item vs the block plan (window, reuse 1, label diversity >= 0.97 of i.i.d.) vs auto."""
    link()
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/loader_sweep.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                       "--skip-asis", "--gpu-jpeg-threads", "0", "--reads", "items,blocks,auto",
                       "--threads", "12,16,24,32", "--reps", "2"], "block_sweep", box_s,
                      env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"})
    log = (OUT / "block_sweep.log").read_text(errors="replace")
    recs = [json.loads(l[len("LOADERSWEEP "):]) for l in log.splitlines() if l.startswith("LOADERSWEEP ")]
    record("block_sweep", rc=rc, s=round(dt, 1), runs=recs, lines=[] if recs else tail[-1500:])


def step_file_reads():
    """Per-file reads (open + read + close) of the in500 JPEGs over 1..32 threads: files/s and machine CPU. As-is image
    loading does one per image; a sandbox that serialises file syscalls (gVisor) caps it there."""
    rc, dt, tail = py(f"""
        import json, os, sys, time
        from concurrent.futures import ThreadPoolExecutor
        sys.path.insert(0, "/home/psnape/git/forebay/zoo")
        import _bench
        root = "{S}/datasets/in500/train/folder"
        files = [os.path.join(d, n) for d, _, ns in os.walk(root) for n in ns][:60000]
        def rd(p):
            with open(p, "rb") as f:
                return len(f.read())
        for t in (1, 4, 8, 12, 16, 24, 32):
            u = _bench.Usage()
            with u:
                t0 = time.perf_counter()
                with ThreadPoolExecutor(t) as ex:
                    n = sum(ex.map(rd, files[:20000], chunksize=64))
                dt = time.perf_counter() - t0
            print("FILEREADS", json.dumps(dict(threads=t, files_s=round(20000 / dt), mb_s=round(n / 1e6 / dt),
                  machine_cores=round(u.machine_cores, 1))), flush=True)
        """, "file_reads", 400)
    record("file_reads", rc=rc, s=round(dt, 1), out=[l for l in tail.splitlines() if l.startswith("FILEREADS")] or tail[-800:])


def step_loader_trace():
    """as-is at 12 and 24 threads, traced (decode-span time per image + where the CPU went)."""
    link()
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/loader_sweep.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--threads", "12,24", "--gpu-jpeg-threads", "0",
                       "--reps", "1", "--steps", "30", "--trace", str(OUT / "traces")], "loader_trace", 400)
    import collections
    spans = {}
    for f in sorted((OUT / "traces").glob("*.json")):
        ev = json.load(open(f))
        ev = ev["traceEvents"] if isinstance(ev, dict) else ev
        names = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
        xs = [e for e in ev if e.get("ph") == "X"]
        wall = max(e["ts"] + e["dur"] for e in xs) - min(e["ts"] for e in xs)
        tot, cnt = collections.Counter(), collections.Counter()
        for e in xs:
            tot[(names.get(e["tid"], "?"), e["name"])] += e["dur"]
            cnt[(names.get(e["tid"], "?"), e["name"])] += 1
        spans[f.name] = dict(wall_s=wall / 1e6, top=[(k[0], k[1], round(v / 1e6, 3), cnt[k], round(v / cnt[k]))
                                                     for k, v in tot.most_common(8)])
        f.unlink()                                    # (traces are large; the summary is kept)
    log = (OUT / "loader_trace.log").read_text(errors="replace")
    recs = [json.loads(l[len("LOADERSWEEP "):]) for l in log.splitlines() if l.startswith("LOADERSWEEP ")]
    record("loader_trace", rc=rc, s=round(dt, 1), runs=recs, spans=spans)


def step_loader_sweep(box_s=600):
    """bench/train/loader_sweep.py: forebay as-is / primed loader alone over threads and jpeg backend, 2 reps."""
    link()
    rc, dt, tail = sh([PY, "-u", "/home/psnape/git/forebay/bench/train/loader_sweep.py",
                       "--index", f"{S}/datasets/zoo/in500-index", "--primed", f"{S}/datasets/zoo/in500-cls-primed3",
                       "--threads", "6,8,12,16,24,32", "--gpu-jpeg-threads", "6,16", "--reps", "2"],
                      "loader_sweep", box_s, env={"TRITON_CACHE_DIR": ROOT + "/vol/triton-cache"})
    log = (OUT / "loader_sweep.log").read_text(errors="replace")
    recs = [json.loads(l[len("LOADERSWEEP "):]) for l in log.splitlines() if l.startswith("LOADERSWEEP ")]
    record("loader_sweep", rc=rc, s=round(dt, 1), runs=recs, lines=[] if recs else tail[-1500:])


STEP = {"preflight": step_preflight, "copy": step_copy, "micro": step_micro,
        "kernels": lambda: kernels("kernels", False), "kernels_cached": lambda: kernels("kernels_cached", True),
        "nvdec": step_nvdec, "gds": step_gds, "hostcheck": step_hostcheck,
        "stage_probe": step_stage_probe, "stage_all": lambda: stage(PACKED + PLAIN),
        "stage_entries": lambda: stage(entry_roots()),
        "zoo_all": lambda: step_zoo(ZOO_ALL, ZOO_BOX), "zoo_remote": lambda: step_zoo(ZOO_REMOTE, ZOO_BOX, tag="remote"),
        "train": step_train, "stage_lsweep": lambda: stage(LSWEEP_ROOTS), "loader_sweep": step_loader_sweep,
        "file_reads": step_file_reads, "loader_trace": step_loader_trace, "block_sweep": step_block_sweep, "hw_sweep": step_hw_sweep, "engine_bench": step_engine_bench, "gpu_alone": step_gpu_alone, "ycc_bench": step_ycc_bench, "split_sweep": step_split_sweep, "train_best": step_train_best, "train_fix": step_train_fix, "closeout": step_closeout,
        "stage_engine": lambda: stage(["datasets/in500/train/folder"]), "kernels_ptx": lambda: step_kernels_ptx(ZOO_BOX), "stage_train": lambda: stage(TRAIN_ROOTS),
        "stage_saturate": lambda: stage(SATURATE_ROOTS), "saturate": step_saturate,
        "stage_sweep": lambda: stage(SWEEP_ROOTS), "zoo_sweep": lambda: step_zoo_sweep(ZOO_BOX), "zoo_small": lambda: step_zoo(ZOO_SMALL, 480),
        "zoo_full": lambda: step_zoo_full(ZOO_FULL_BOX), "multigpu": step_multigpu, "multigpu_split": step_multigpu_split, "multigpu_a100": step_multigpu_a100, "multigpu_probe": step_multigpu_probe}

if __name__ == "__main__":
    names = {"zoo": ZOO_STEPS, "trial": TRIAL_STEPS, "smoke": SMOKE, "probe": PROBE, "full": FULL, "sweep": SWEEP_STEPS, "trainbench": TRAIN_STEPS, "a100": A100, "lsweep": LSWEEP_STEPS, "files": FILES_STEPS, "blocks": BLOCKS_STEPS, "hw": HW_STEPS, "engine": ENGINE_STEPS, "gpualone": GPUALONE_STEPS, "ycc": YCC_STEPS, "split": SPLIT_STEPS, "trainbest": TRAINBEST_STEPS, "trainfix": TRAINFIX_STEPS, "closeout": CLOSEOUT_STEPS, "multigpu": MULTIGPU_STEPS, "multigpu_split": MULTIGPU_SPLIT_STEPS, "multigpu_a100": MULTIGPU_A100_STEPS, "multigpu_probe": MULTIGPU_PROBE_STEPS, "saturate": SATURATE_STEPS}.get(STEPS, STEPS).split(",")
    t_all = time.time()
    if DONE_STEPS:
        record("resume", done=sorted(DONE_STEPS), zoo_rows=len(DONE_ZOO), train_configs=len(DONE_TRAIN))
    for n in names:
        if n in DONE_STEPS and not n.startswith(("stage", "copy")):
            continue
        t0 = time.time()
        try:
            STEP[n]()
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 (log and move on: never debug on the clock)
            record(n, error=repr(e)[:1000])
        record("step_done", name=n, s=round(time.time() - t0, 1))
    record("ALL_DONE", s=round(time.time() - t_all, 1))
