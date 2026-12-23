"""The zoo's result tables: python bench/modal/zoo_tables.py RESULTS_DIR [RESULTS_DIR ...] [--machine TEXT] [--write]

RESULTS_DIR is a run's directory (bench/modal/results/<run>, or a zoo/run.py --out directory): its results.jsonl
holds each entry's ZOOBENCH line (runbook `full` records, or zoo/run.py rows). Prints, as markdown:

- the Performance page's throughput table (a column for each of the five rows of zoo/_bench.py) and its memory /
  first-batch table;
- each entry's full row set (every loader the bench compares), as in its example page.

With --write it also replaces, in docs/examples/<entry>.md, the table under "## Throughput" and the machine named
in the paragraph above it, so the examples quote the same run. The entry column of the Performance tables keeps
the descriptions already there; the prose around the tables (what binds, caveats) is not touched and needs
reading against the run's profiles.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD_MACHINE = re.compile(r"on an RTX 2060 SUPER\s+\(8 GB\)\s+with\s+a\s+Ryzen\s+5\s+3600\s+\(6\s+cores,\s+12\s+threads\)"
                         r"(,\s+32\s+GB\s+of\s+RAM)?")


def load(run_dir: str) -> dict[str, dict]:
    """Entry -> its last ZOOBENCH record in the run."""
    out: dict[str, dict] = {}
    with open(os.path.join(run_dir, "results.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            for b in r.get("bench") or []:                                  # (runbook zoo_full records)
                out[b["entry"]] = b
            for b in r.get("rows") or []:                                   # (zoo/run.py records)
                if b.get("kind") == "zoobench":
                    out[b["entry"]] = b
    return out


def _rate(v: float) -> str:
    return f"{v:,.0f}/s" if v >= 10 else f"{v:.2f}/s"


def _x(v: float, base: float) -> str:
    return f" (x{v / base:.1f})" if base > 0 else ""


#: The rows every bench has, in order (zoo/_bench.py: TIERS); a row an entry lacks is an empty cell.
UPSTREAM, OPTIMIZED = "upstream default", "optimized torch"
TIERS = (UPSTREAM, OPTIMIZED, "forebay default", "forebay tuned", "forebay primed")


def _settings(b: dict, row: str) -> str:
    """The workers a torch row was tuned to, in brackets."""
    w = b.get("settings", {}).get(row, {}).get("num_workers")
    return "" if w is None else f" ({w} workers)"


def throughput(results: dict[str, dict], descriptions: dict[str, str]) -> list[str]:
    """A column per row of TIERS; the forebay columns with their ratio to upstream default and to optimized torch."""
    rows = ["| entry | " + " | ".join(TIERS) + " |", "|---" * (len(TIERS) + 1) + "|"]
    for name, b in results.items():
        r = b["samples_per_s"]
        cells = []
        for k in TIERS:
            if k not in r:
                cells.append("")
            elif k in (UPSTREAM, OPTIMIZED):
                cells.append(_rate(r[k]) + _settings(b, k))
            else:
                over = [f"x{r[k] / r[c]:.1f}" for c in (UPSTREAM, OPTIMIZED) if r.get(c)]
                cells.append(_rate(r[k]) + (f" ({', '.join(over)})" if over else ""))
        rows.append(f"| {descriptions.get(name, name)} | " + " | ".join(cells) + " |")
    return rows


def memory(results: dict[str, dict]) -> list[str]:
    rows = ["| entry: RAM / VRAM / first batch | " + " | ".join(TIERS) + " |", "|---" * (len(TIERS) + 1) + "|"]
    for name, b in results.items():
        cells = []
        for k in TIERS:
            m, fb = b["memory"].get(k), b["first_batch"].get(k, {})
            cells.append("" if m is None else f"+{m['ram_added_gb']:.1f} / +{m['vram_added_gb']:.1f} / "
                         f"{fb.get('warm_s', float('nan')):.2f} s")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return rows


def entry_table(b: dict) -> list[str]:
    """One row per loader: rate, against the first loader (upstream default), memory added and the warm first batch."""
    items = list(b["samples_per_s"].items())
    base = items[0][1]
    rows = ["| loader | rate | vs upstream | RAM added | VRAM added | first batch |", "|---|---|---|---|---|---|"]
    for i, (k, v) in enumerate(items):
        m, fb = b["memory"].get(k, {}), b["first_batch"].get(k, {})
        rows.append(f"| {k} | {_rate(v)} | {'' if i == 0 else f'x{v / base:.1f}' if base > 0 else ''} | "
                    f"{m.get('ram_added_gb', 0):.1f} GB | {m.get('vram_added_gb', 0):.1f} GB | "
                    f"{fb.get('warm_s', float('nan')):.2f} s |")
    return rows


def _descriptions() -> dict[str, str]:
    """The Performance page's entry cells, by entry name."""
    out = {}
    path = os.path.join(REPO, "docs", "performance", "index.md")
    for line in open(path):
        m = re.match(r"\| (\[(\w+)\]\([^)]*\)[^|]*)\|", line)
        if m:
            out[m.group(2)] = m.group(1).strip()
    return out


def write_example(name: str, b: dict, machine: str) -> bool:
    """Replace docs/examples/<name>.md's throughput table and machine; False when the page has no such section."""
    path = os.path.join(REPO, "docs", "examples", f"{name}.md")
    if not os.path.exists(path):
        return False
    text = open(path).read()
    m = re.search(r"## Throughput\n(.*?)\n\n(\|.*?\n)(?=\n|\Z)", text, re.S)
    if not m:
        return False
    para = OLD_MACHINE.sub(f"on {machine}", m.group(1))
    table = "\n".join(entry_table(b)) + "\n"
    text = text[:m.start()] + f"## Throughput\n{para}\n\n{table}" + text[m.end():]
    open(path, "w").write(text)
    return True


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="+", help="run directories; an entry in a later run replaces the earlier one")
    ap.add_argument("--machine", default="an A100-SXM4-40GB with 16 cores and 64 GiB",
                    help="the machine, as the docs name it")
    ap.add_argument("--write", action="store_true", help="rewrite the example pages' throughput tables")
    a = ap.parse_args(argv)
    res: dict[str, dict] = {}
    for d in a.run_dir:
        res.update(load(d))
    if not res:
        print(f"{a.run_dir}: no ZOOBENCH results", file=sys.stderr)
        return 1
    any_b = next(iter(res.values()))
    print(f"<!-- {len(res)} entries from {', '.join(a.run_dir)}; GPU {any_b.get('gpu')}, {any_b.get('cpus')} CPUs, memory "
          f"{any_b.get('memory_method')} -->\n")
    print("\n".join(throughput(res, _descriptions())) + "\n")
    print("\n".join(memory(res)) + "\n")
    for name, b in res.items():
        print(f"### {name}\n\n" + "\n".join(entry_table(b)) + "\n")
        if a.write:
            print(f"<!-- docs/examples/{name}.md: {'rewritten' if write_example(name, b, a.machine) else 'no Throughput table'} -->\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
