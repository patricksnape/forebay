"""Image loaders of several projects on one input: random 224 px crops with flips of ImageNet-500/100's JPEGs, in
batches of 256, uint8 [B, 3, 224, 224] and labels on the GPU. Writes the table of docs/performance/loaders.md.

    python bench/loadbench/compare_images.py prepare   # each project's format from the JPEGs, timed: prepare.json
    python bench/loadbench/compare_images.py check     # a sheet of each loader's images, and their mean and spread
    python bench/loadbench/compare_images.py sweep     # each loader's worker or thread counts and decoders, once, alone and training
    python bench/loadbench/compare_images.py final     # each loader's best settings: alone, training, from a cold disk
    python bench/loadbench/compare_images.py report    # the tables, medians and ranges

Every run is a process of its own, in the environment of its loader (`ENVS`: their pins conflict). `alone` and `train`
have the data in the page cache, warm up for 10 s and at least 20 batches, and measure 20 s; `train` steps a ResNet-18
on every batch, at the setting that trains fastest: worker processes compete with the training loop for the cores.
`cold` drops the loader's data from the page cache and times its first epoch from building the loader.
Rounds alternate the loaders. Run it on an idle machine, in a memory-capped unit (see bench/migrate/workers.py).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.expanduser("~/.cache/claude-scratch")
FOLDER = f"{ROOT}/datasets/in500/train/folder"
OUT = f"{ROOT}/compare"
IMAGES, CLASSES, BATCH = 14959, 100, 256
ENVS = {n: f"{ROOT}/bench-envs/{n}/bin/python" for n in ("main", "dali", "ffcv", "mds", "spdl")}

#: name: (environment, loader, its data, the settings the sweep tries)
LOADERS: dict[str, tuple[str, str, str, list[dict]]] = {
    "forebay": ("main", "forebay_images.forebay", f"{OUT}/fb", [{}]),
    "forebay-gpu": ("main", "forebay_images.forebay", f"{OUT}/fb", [{"jpeg": "gpu"}]),
    "dali": ("dali", "dali_images.dali", FOLDER, [{"threads": t, "dynamic": d} for d in (False, True) for t in (9, 12)]),
    "dali-cpu": (
        "dali",
        "dali_images.dali",
        FOLDER,
        [{"threads": t, "dynamic": d, "decoder": "cpu"} for d in (False, True) for t in (9, 12)],
    ),
    "ffcv": ("ffcv", "ffcv_images.ffcv", f"{OUT}/in500.beton", [{"workers": w} for w in (6, 9, 12)]),
    "torch": ("main", "images.torch_folder", FOLDER, [{"workers": w} for w in (6, 8, 10, 12)]),
    "webdataset": ("mds", "images.wds", f"{OUT}/wds", [{"workers": w} for w in (6, 9, 12)]),
    "streaming": ("mds", "images.mds", f"{OUT}/mds", [{"workers": w} for w in (6, 9, 12)]),
    "spdl": ("spdl", "spdl_images.spdl", FOLDER, [{"threads": t, "chunk": c} for t in (12, 16) for c in (32, 64)]),
}
#: `train` gives these loaders epochs of 50 passes over the images (2,900 batches): they stop and restart at the end of
#: an epoch, which 58 batches would count far more often than a full-size dataset does. FFCV restarts too, and does not start on a list that repeats its images.
LONG_EPOCHS = {"torch", "streaming"}
ARG = {"forebay": "uri", "forebay-gpu": "uri", "ffcv": "beton", "webdataset": "pattern", "streaming": "local"}


def config(name: str, setting: dict) -> dict:
    data = LOADERS[name][2]
    if name == "webdataset":
        n = len([f for f in os.listdir(data) if f.endswith(".tar")])
        data = f"{data}/shard-{{00000..{n - 1:05d}}}.tar"
    return {ARG.get(name, "root"): data, "batch": BATCH, **setting}


def data_paths(name: str) -> list[str]:
    # (forebay's index names the JPEGs in place)
    return [LOADERS[name][2], FOLDER] if name.startswith("forebay") else [LOADERS[name][2]]


def run(name: str, setting: dict, mode: str, out: str) -> None:
    if name == "no-loader":
        env, loader, cfg, data = "main", "images.one_batch", {"batch": BATCH}, []
    else:
        env, loader, _, _ = LOADERS[name]
        cfg, data = config(name, setting), data_paths(name)
        if mode == "train" and name in LONG_EPOCHS:
            cfg["repeat"] = 50
    cmd = [ENVS[env], "-m", "loadbench.run", loader, "--cfg", json.dumps(cfg), "--out", out]
    cmd += ["--tag", f"{name}/{mode}"]
    if mode == "cold":
        cmd += ["--evict", *data, "--first-epoch", str(IMAGES // BATCH)]
    else:
        if data:
            subprocess.run([sys.executable, "-m", "loadbench.cache", "warm", *data], cwd=HERE, check=True,
                           stdout=subprocess.DEVNULL)
        cmd += ["--warmup", "20", "--warmup-s", "10", "--batches", "20", "--seconds", "20"]
        if mode == "train":
            cmd += ["--train", str(CLASSES)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=600, check=False)
    print(f"{name} {mode} {json.dumps(setting)}:", (r.stdout.strip().splitlines() or ["no output"])[-1], flush=True)
    if r.returncode:
        print(r.stderr[-1500:], flush=True)
    time.sleep(8)  # (forked workers outlive the run for a few seconds, and hold its GPU memory)


def prepare() -> None:
    os.makedirs(OUT, exist_ok=True)
    index = (
        "import forebay; forebay.index.files({!r}, {!r}, fields_from_path=forebay.index.IMAGE_FOLDER, "
        "overwrite=True)".format(f"{OUT}/fb", f"{FOLDER}/**/*.jpg")
    )
    steps = {
        "forebay": [ENVS["main"], "-c", index],
        "ffcv": [ENVS["ffcv"], "-m", "loadbench.convert_ffcv", FOLDER, f"{OUT}/in500.beton"],
        "streaming": [ENVS["mds"], "-m", "loadbench.convert_images", FOLDER, OUT, "--only", "mds"],
        "webdataset": [ENVS["mds"], "-m", "loadbench.convert_images", FOLDER, OUT, "--only", "wds"],
    }
    done = {}
    for name, cmd in steps.items():
        dest = LOADERS[name][2]
        if name == "streaming" and os.path.isdir(dest):
            shutil.rmtree(dest)  # (MDSWriter refuses a directory that holds files)
        subprocess.run([sys.executable, "-m", "loadbench.cache", "warm", FOLDER], cwd=HERE, check=True)
        t = time.perf_counter()
        subprocess.run(cmd, cwd=HERE, check=True)
        s = time.perf_counter() - t
        done[name] = {"seconds": s, "bytes": int(subprocess.check_output(["du", "-sb", dest]).split()[0])}
        print(name, done[name], flush=True)
    with open(f"{OUT}/prepare.json", "w") as f:
        json.dump(done, f, indent=1)


CHECK = """
import importlib, json, sys, torch
from loadbench.measure import _to_gpu
mod, fn = sys.argv[1].rsplit(".", 1)
it = iter(getattr(importlib.import_module("loadbench.loaders." + mod), fn)(**json.loads(sys.argv[2])))
xs, ys = zip(*(_to_gpu(next(it), "cuda") for _ in range(30)))
x, y = torch.cat([v[:, :, ::4, ::4] for v in xs]).float(), torch.cat([v.view(-1) for v in ys])
print(xs[0].dtype, tuple(xs[0].shape), xs[0].device, "mean", [round(v, 1) for v in x.mean((0, 2, 3)).tolist()],
      "std", [round(v, 1) for v in x.std((0, 2, 3)).tolist()], "labels", int(y.min()), int(y.max()),
      len(y.unique()), "same batch twice" if torch.equal(xs[0], xs[1]) else "")
from torchvision.utils import save_image
order = ys[0].view(-1).argsort()[:16]
save_image(xs[0][order].float() / 255, sys.argv[3], nrow=8)
print("labels of the sheet", ys[0].view(-1)[order].tolist(), flush=True)
import os; os._exit(0)
"""


def check() -> None:
    for name, (env, loader, _, settings) in LOADERS.items():
        cmd = [ENVS[env], "-c", CHECK, loader, json.dumps(config(name, settings[0])), f"{OUT}/sheet-{name}.png"]
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=300, check=False)
        print(f"== {name}\n{r.stdout.strip() or r.stderr[-1500:]}", flush=True)


def rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def setting_of(name: str, rec: dict) -> dict:
    return {k: v for k, v in rec["cfg"].items() if k not in (ARG.get(name, "root"), "batch", "repeat")}


def best(mode: str) -> dict[str, dict]:
    """Each loader's fastest setting of the sweep in `mode`, "alone" or "train"."""
    got = rows(f"{OUT}/sweep.jsonl")
    return {
        name: setting_of(
            name, max((r for r in got if r["tag"] == f"{name}/{mode}"), key=lambda r: r["samples_per_s"])
        )
        for name in LOADERS
    }


def report() -> None:
    got, prep, chosen = rows(f"{OUT}/final.jsonl"), json.load(open(f"{OUT}/prepare.json")), {m: best(m) for m in ("alone", "train")}

    def of(name: str, mode: str, key: str) -> list[float]:
        return [r[key] for r in got if r["tag"] == f"{name}/{mode}"]

    def mid(v: list[float], form: str = ",.0f") -> str:
        return f"{statistics.median(v):{form}} ({min(v):{form}} to {max(v):{form}})"

    print("| loader | settings, alone and training | alone | training | cold epoch, s | CPU cores | RAM | GPU memory | first batch, s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in sorted(LOADERS, key=lambda n: -statistics.median(of(n, "alone", "samples_per_s"))):
        med = {k: statistics.median(of(name, "alone", k)) for k in
               ("cpu_cores", "own_peak_gb", "vram_added_gb", "first_batch_s")}
        print(f"| {name} | {chosen['alone'][name]} {chosen['train'][name]} | {mid(of(name, 'alone', 'samples_per_s'))} "
              f"| {mid(of(name, 'train', 'samples_per_s'))} | {mid(of(name, 'cold', 'epoch_s'), '.1f')} "
              f"| {med['cpu_cores']:.1f} | {med['own_peak_gb']:.1f} | {med['vram_added_gb']:.1f} "
              f"| {med['first_batch_s']:.1f} |")
    print("training without a loader:", mid(of("no-loader", "train", "samples_per_s")))
    print("\nprepare:", json.dumps(prep))
    print("training, share of the time waiting for a batch:",
          {n: round(statistics.median(of(n, "train", "wait_share")), 2) for n in LOADERS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("prepare", "check", "sweep", "final", "report"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--modes", nargs="*", default=["alone", "train", "cold"])
    ap.add_argument("--only", nargs="*", default=list(LOADERS))
    a = ap.parse_args()
    if a.mode == "sweep":
        for name in a.only:
            for s in LOADERS[name][3]:
                for mode in a.modes:
                    if mode != "cold":
                        run(name, s, mode, f"{OUT}/sweep.jsonl")
    elif a.mode == "final":
        chosen = {m: best("train" if m == "train" else "alone") for m in a.modes}
        for _ in range(a.rounds):
            for mode in a.modes:
                for name in a.only:
                    run(name, chosen[mode][name], mode, f"{OUT}/final.jsonl")
            if "train" in a.modes:
                run("no-loader", {}, "train", f"{OUT}/final.jsonl")
    else:
        {"prepare": prepare, "check": check, "report": report}[a.mode]()


if __name__ == "__main__":
    main()
