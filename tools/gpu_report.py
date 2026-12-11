"""The signed GPU test report: its format, and the check that `.github/workflows/gpu-report.yml` runs on it.

`tools/gpu_check.py` runs the GPU suite at a pull request's head commit and writes a report: a one-line JSON
object (the commit, the counts, the failing and skipped tests, the GPU and its libraries, the JUnit XML's
sha256), signed with `ssh-keygen -Y sign` in the namespace `forebay-gpu-report`. Posted as a PR comment, it is
checked here against the SSH keys GitHub lists for the commenter, and against the PR's head commit. A report
that passes becomes the commit status `gpu (self-reported)`: who ran the suite, where, and with what result.
It does not prove the suite ran; it makes the claim attributable to the commenter's GitHub key.

    python tools/gpu_report.py verify EVENT_JSON     # in the workflow: the issue_comment event

Standard library only: the workflow runs it from the base branch, with nothing installed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any

#: The first line of a report comment.
MARKER = "<!-- forebay-gpu-report v1 -->"
#: The `ssh-keygen -Y` namespace reports are signed in.
NAMESPACE = "forebay-gpu-report"
#: The commit status a verified report sets (a maintainer's own run sets `gpu`).
CONTEXT = "gpu (self-reported)"
SCHEMA = 1

_BLOCK = re.compile(r"```(json|sig)\n(.*?)\n```", re.S)


def canonical(report: dict[str, Any]) -> str:
    """Return the report as the one line of JSON that is signed and posted."""
    return json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def passed(report: dict[str, Any]) -> bool:
    """Whether the report is a pass: tests ran, and none failed or errored."""
    c = report["counts"]
    return bool(c["passed"] > 0 and c["failed"] == 0 and c["errors"] == 0)


def summary(report: dict[str, Any]) -> str:
    """Return one line for a commit status (GitHub keeps 140 characters)."""
    c, g = report["counts"], report["gpu"]
    line = f"{c['passed']} passed, {c['failed'] + c['errors']} failed, {c['skipped']} skipped · {g['name']}"
    return line[:140]


def render_comment(report: dict[str, Any], signature: str) -> str:
    """Return the PR comment that carries the signed report."""
    c, g = report["counts"], report["gpu"]
    lines = [MARKER, f"**GPU suite at `{report['sha'][:12]}`: {'pass' if passed(report) else 'FAIL'}** "
             f"({c['passed']} passed, {c['failed']} failed, {c['errors']} errors, {c['skipped']} skipped, "
             f"{report['seconds'] / 60:.0f} min)", "",
             f"{g['name']} (compute {g['compute']}), driver {g['driver']}; {report['platform']}; "
             f"Python {report['python']}", ""]
    if report["failed_tests"]:
        lines += ["Failed:", "", *[f"- `{t}`" for t in report["failed_tests"][:50]], ""]
    lines += ["<details><summary>Signed report (checked by the gpu-report workflow)</summary>", "",
              "```json", canonical(report), "```", "", "```sig", signature.strip(), "```", "", "</details>"]
    return "\n".join(lines) + "\n"


def parse_comment(body: str) -> tuple[str, str] | None:
    """Return the report line and its signature from a comment, or None when it holds no report."""
    body = body.replace("\r\n", "\n")
    if not body.startswith(MARKER):
        return None
    blocks = dict((kind, text.strip()) for kind, text in _BLOCK.findall(body))
    if "json" not in blocks or "sig" not in blocks:
        return None
    return blocks["json"], blocks["sig"] + "\n"


def _api(path: str, token: str, data: dict[str, Any] | None = None) -> Any:
    req = urllib.request.Request(f"https://api.github.com{path}", method="POST" if data is not None else "GET",
                                 data=None if data is None else json.dumps(data).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def check_signature(line: str, signature: str, login: str, keys: list[str]) -> bool:
    """Whether `signature` is `login`'s signature of `line`, by one of `keys` (their GitHub SSH keys)."""
    if not keys:
        return False
    with tempfile.TemporaryDirectory() as d:
        allowed = os.path.join(d, "allowed_signers")
        with open(allowed, "w") as f:
            for k in keys:
                f.write(f'{login} namespaces="{NAMESPACE}" {k}\n')
        sig = os.path.join(d, "report.sig")
        with open(sig, "w") as f:
            f.write(signature)
        r = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", allowed, "-I", login, "-n", NAMESPACE, "-s", sig],
                           input=line.encode(), capture_output=True)
        return r.returncode == 0


def verify(event_path: str) -> int:
    """Check the report in an issue_comment event and set the commit status; return the exit code."""
    token, repo = os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"]
    event = json.load(open(event_path))
    comment, issue = event["comment"], event["issue"]
    found = parse_comment(comment["body"])
    if found is None or "pull_request" not in issue:
        print("no report in this comment")
        return 0
    line, signature = found
    login = comment["user"]["login"]
    try:
        report = json.loads(line)
    except json.JSONDecodeError:
        print("the report is not JSON")
        return 1
    if report.get("schema") != SCHEMA or report.get("repo") != repo or report.get("pr") != issue["number"]:
        print(f"the report is for another repository, PR or schema: {report.get('repo')} #{report.get('pr')}")
        return 1
    head = _api(f"/repos/{repo}/pulls/{issue['number']}", token)["head"]["sha"]
    if report.get("sha") != head:
        print(f"the report is for {report.get('sha')}, not the PR's head {head}: run tools/gpu_check.py again")
        return 1
    keys = [k["key"] for k in _api(f"/users/{login}/ssh_signing_keys", token)]
    keys += [k["key"] for k in _api(f"/users/{login}/keys", token)]
    if not check_signature(line, signature, login, keys):
        print(f"the signature is not by one of {login}'s SSH keys on GitHub")
        return 1
    state = "success" if passed(report) else "failure"
    _api(f"/repos/{repo}/statuses/{head}", token,
         {"state": state, "context": CONTEXT, "description": f"{summary(report)} · @{login}"[:140],
          "target_url": comment["html_url"]})
    print(f"{CONTEXT}: {state} on {head} ({summary(report)}, @{login})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "verify":
        sys.exit(__doc__)
    sys.exit(verify(sys.argv[2]))
