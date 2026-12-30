"""Run forebay's GPU suite at a pull request's head commit, and report the result to the pull request.

    python tools/gpu_check.py --pr 123 --python ~/envs/forebay/bin/python --comment   # anyone: a signed report
    python tools/gpu_check.py --pr 123 --python ... --status                          # maintainers: the gpu status

The commit is checked out in its own worktree (under ~/.cache/forebay-gpu-check), built into the environment of
`--python` (it needs maturin, the test dependencies, and the build's system dependencies: see Building from source),
and tested with FOREBAY_GPU_TESTS=1. The report records the commit, the counts, the failed and skipped tests, the
GPU, the driver and the NVIDIA wheels, and is signed with your SSH key (`--key`; default: git's
user.signingkey, else ~/.ssh/id_ed25519). Its key must be on your GitHub account (as a signing or an authentication
key) for the gpu-report workflow to accept it.

`--comment` posts the report on the pull request; the workflow then sets the commit status `gpu (self-reported)`.
`--status` sets the status `gpu` directly, which needs write access to the repository. Both use the `gh` CLI.

`--memory 28G` runs the suite in its own `systemd-run --user` unit with that memory cap (Linux), so a test that
runs away is killed alone.

`--workers 6` (the default) spreads the suite over six pytest-xdist processes that share the GPU; the Python that
runs it needs pytest-xdist. `--workers 0` runs it in one process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gpu_report  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = pathlib.Path.home() / ".cache" / "forebay-gpu-check"


def sh(*cmd: str, cwd: pathlib.Path | None = None, env: dict[str, str] | None = None) -> str:
    """Run a command and return its stdout; fail loudly."""
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def resolve(pr: int | None, ref: str, remote: str) -> tuple[str, str]:
    """Return (repository, commit sha) to test: the PR's head, fetched from `remote`, or `ref`."""
    repo = sh("gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner", cwd=ROOT)
    if pr is None:
        return repo, sh("git", "rev-parse", f"{ref}^{{commit}}", cwd=ROOT)
    head = sh("gh", "pr", "view", str(pr), "--json", "headRefOid", "-q", ".headRefOid", cwd=ROOT)
    sh("git", "fetch", "-q", remote, f"pull/{pr}/head", cwd=ROOT)
    if sh("git", "rev-parse", "FETCH_HEAD", cwd=ROOT) != head:
        sys.exit(f"PR #{pr} moved while fetching (head {head}): run again")
    return repo, head


def worktree(sha: str) -> pathlib.Path:
    """Check `sha` out in this tool's worktree (one, reused: the build directory stays warm)."""
    wt = CACHE / "worktree"
    if wt.exists():
        sh("git", "checkout", "-q", "--detach", sha, cwd=wt)
        sh("git", "clean", "-qfdx", cwd=wt)
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        sh("git", "worktree", "add", "-q", "--detach", str(wt), sha, cwd=ROOT)
    return wt


def build(wt: pathlib.Path, python: str) -> None:
    """Build the extension from the worktree and install it into `python`'s environment."""
    out = CACHE / "wheels"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("forebay-*.whl"):
        old.unlink()
    env = dict(os.environ, CARGO_TARGET_DIR=str(CACHE / "target"))
    print("building ...", flush=True)
    subprocess.run([python, "-m", "maturin", "build", "--release", "-i", python, "-o", str(out)],
                   cwd=wt / "python", env=env, check=True)
    (wheel,) = out.glob("forebay-*.whl")
    subprocess.run([python, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheel)], check=True)


def run_suite(wt: pathlib.Path, python: str, run_dir: pathlib.Path, memory: str | None, workers: int) -> float:
    """Run the suite with FOREBAY_GPU_TESTS=1 (JUnit XML and log into `run_dir`); return the seconds taken."""
    junit, log = run_dir / "junit.xml", run_dir / "pytest.log"
    cmd = [python, "-m", "pytest", "-q", "-p", "randomly", str(wt / "python" / "tests"), f"--junitxml={junit}"]
    if workers > 0:
        cmd += ["-n", str(workers), "--dist", "load"]  # (pytest-xdist: tests spread over worker processes)
    env = {k: v for k, v in os.environ.items() if k.startswith(("FOREBAY_", "AWS_"))}
    env["FOREBAY_GPU_TESTS"] = "1"
    if memory is not None:
        cmd = ["systemd-run", "--user", "--wait", "--collect", "--quiet", f"--working-directory={run_dir}",
               "-p", f"MemoryMax={memory}", "-p", "MemorySwapMax=2G",
               *[f"--setenv={k}={v}" for k, v in env.items()], "bash", "-c",
               f"{shlex.join(cmd)} > {shlex.quote(str(log))} 2>&1"]
        run_env = None
    else:
        run_env = dict(os.environ, **env)
    print(f"testing ... (log: {log})", flush=True)
    t0 = time.monotonic()
    with open(log, "a") if memory is None else open(os.devnull, "w") as out:
        subprocess.run(cmd, cwd=run_dir, env=run_env, stdout=out, stderr=subprocess.STDOUT)  # (failures: in the XML)
    if not junit.exists():
        sys.exit(f"the suite wrote no results: see {log}")
    return time.monotonic() - t0


def results(junit: pathlib.Path) -> dict[str, Any]:
    """Return the counts and the failed / skipped test ids from the JUnit XML."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    failed: list[str] = []
    skipped: list[str] = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        tid = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None:
            counts["failed"] += 1
            failed.append(tid)
        elif case.find("error") is not None:
            counts["errors"] += 1
            failed.append(tid)
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
            skipped.append(tid)
        else:
            counts["passed"] += 1
    return {"counts": counts, "failed_tests": sorted(failed), "skipped_tests": sorted(skipped),
            "junit_sha256": hashlib.sha256(junit.read_bytes()).hexdigest()}


def machine(python: str) -> dict[str, Any]:
    """Return the GPU, driver, Python and NVIDIA / torch / Triton wheels the suite ran with."""
    name, driver, compute = (s.strip() for s in sh(
        "nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader").splitlines()[0]
        .split(","))
    probe = ("import importlib.metadata as m, json, platform; print(json.dumps({'python': platform.python_version(), "
             "'wheels': sorted(f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions() "
             "if d.metadata['Name'].lower().startswith(('nvidia-', 'torch', 'triton', 'cupy', 'jax', 'forebay')))}))")
    env = json.loads(sh(python, "-c", probe, cwd=CACHE))
    return {"gpu": {"name": name, "driver": driver, "compute": compute}, "python": env["python"],
            "wheels": env["wheels"], "platform": f"{platform.system()} {platform.machine()}"}


def signing_key(key: str | None) -> str:
    """Return the SSH private key to sign with."""
    if key is not None:
        return os.path.expanduser(key)
    try:
        if sh("git", "config", "gpg.format", cwd=ROOT) == "ssh":
            k = os.path.expanduser(sh("git", "config", "user.signingkey", cwd=ROOT))
            return k[:-4] if k.endswith(".pub") and os.path.exists(k[:-4]) else k
    except subprocess.CalledProcessError:
        pass
    return os.path.expanduser("~/.ssh/id_ed25519")


def sign(line: str, key: str, run_dir: pathlib.Path) -> str:
    """Sign `line` with `key` (ssh-keygen -Y sign; an agent holding the key also works); return the signature."""
    path, sig = run_dir / "report.json", run_dir / "report.json.sig"
    path.write_text(line)
    sig.unlink(missing_ok=True)  # (ssh-keygen asks before overwriting one)
    subprocess.run(["ssh-keygen", "-Y", "sign", "-q", "-f", key, "-n", gpu_report.NAMESPACE, str(path)], check=True)
    return sig.read_text()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", type=int, help="the pull request to test (its head commit)")
    ap.add_argument("--ref", default="HEAD", help="without --pr: the commit to test")
    ap.add_argument("--python", required=True, help="the environment to build into and test with")
    ap.add_argument("--remote", default="origin", help="the remote that has the pull request")
    ap.add_argument("--key", help="the SSH private key to sign with")
    ap.add_argument("--memory", help="run the suite in a systemd-run unit with this MemoryMax (e.g. 28G)")
    ap.add_argument("--workers", type=int, default=6,
                    help="pytest-xdist worker processes (default 6; 0 runs the suite in one process)")
    ap.add_argument("--no-build", action="store_true", help="test the forebay already installed (it must be built "
                    "from this commit: the report says so either way)")
    ap.add_argument("--comment", action="store_true", help="post the signed report on the pull request")
    ap.add_argument("--status", action="store_true", help="set the commit status `gpu` (needs write access)")
    a = ap.parse_args()
    if a.comment and a.pr is None:
        ap.error("--comment needs --pr")
    python = os.path.abspath(os.path.expanduser(a.python))

    repo, sha = resolve(a.pr, a.ref, a.remote)
    wt = worktree(sha)
    if not a.no_build:
        build(wt, python)
    run_dir = CACHE / "runs" / f"{sha[:12]}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)
    seconds = run_suite(wt, python, run_dir, a.memory, a.workers)
    report = {"schema": gpu_report.SCHEMA, "repo": repo, "pr": a.pr, "sha": sha, "built": not a.no_build,
              "seconds": round(seconds), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              **results(run_dir / "junit.xml"), **machine(python)}
    line = gpu_report.canonical(report)
    signature = sign(line, signing_key(a.key), run_dir)
    body = gpu_report.render_comment(report, signature)
    (run_dir / "comment.md").write_text(body)
    print(f"{'pass' if gpu_report.passed(report) else 'FAIL'}: {gpu_report.summary(report)}\nreport: {run_dir}")
    if a.comment:
        url = sh("gh", "pr", "comment", str(a.pr), "--body-file", str(run_dir / "comment.md"), cwd=ROOT)
        print(f"posted: {url}")
    if a.status:
        state = "success" if gpu_report.passed(report) else "failure"
        sh("gh", "api", f"repos/{repo}/statuses/{sha}", "-f", f"state={state}", "-f", "context=gpu",
           "-f", f"description={gpu_report.summary(report)}", cwd=ROOT)
        print(f"status gpu: {state} on {sha[:12]}")


if __name__ == "__main__":
    main()
