"""The zoo's result tables: python bench/modal/zoo_tables.py RESULTS_DIR [RESULTS_DIR ...] [--local DIR ...] [--full-local DIR ...] [--write]

RESULTS_DIR is a run's directory (bench/modal/results/<run>, or a zoo/run.py --out directory): its results.jsonl
holds each entry's ZOOBENCH line (runbook `full` records, or zoo/run.py rows). Prints, as markdown:

- the Performance page's throughput table (a column for each of the five rows of zoo/_bench.py) and its memory /
  first-batch table;
- each entry's full row set (every loader the bench compares), as in its example page.

Pass the A100 runs first, then --local followed by the Ryzen runs and optionally --full-local
followed by the longer Ryzen runs. With --write these replace the marked tables in the docs and README.
Supply the complete set of runs in chronological order. Later results replace earlier ones.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = Path(REPO) / "docs"
LABELS = ("A100", "Local Ryzen")


def load(run_dir: str) -> dict[str, dict]:
    """Return the last successful measurement for each entry, excluding preflight runs."""
    out: dict[str, dict] = {}
    with open(os.path.join(run_dir, "results.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("rc", 0) != 0 or r.get("step", "full") != "full":
                continue
            for b in r.get("bench") or []:                                  # (runbook zoo_full records)
                out[b["entry"]] = b
            for b in r.get("rows") or []:                                   # (zoo/run.py records)
                if b.get("kind") == "zoobench":
                    out[b["entry"]] = b
    return out


def _rate(v: float) -> str:
    return f"{v:,.0f}/s" if v >= 100 else f"{v:.2f}/s"


#: The rows every bench has, in order (zoo/_bench.py: TIERS); a row an entry lacks is an empty cell.
UPSTREAM, OPTIMIZED = "upstream default", "optimized torch"
TIERS = (UPSTREAM, OPTIMIZED, "forebay default", "forebay tuned", "forebay primed")


def _settings(b: dict, row: str) -> str:
    """The workers a torch row was tuned to, in brackets."""
    w = b.get("settings", {}).get(row, {}).get("num_workers")
    return "" if w is None else f" ({w} worker{'s' if w != 1 else ''})"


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


def vram_added(record: dict, key: str, unit: str = "") -> str:
    """NVML reports neither a GPU name nor memory when the bindings are unavailable."""
    memory = record["memory"][key]
    if not record.get("gpu") and not memory["vram_gb"]:
        return "—"
    return f"{memory['vram_added_gb']:.2f}{unit}"


def entry_table(b: dict, latent: dict | None = None) -> list[str]:
    """Show all measured loaders, including variants that deliver different outputs."""
    rates = b["samples_per_s"]
    rows = ["| Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |",
            "|---|---:|---:|---:|---:|---:|"]
    for record in (b, latent):
        if not record:
            continue
        measured = record["samples_per_s"]
        for key in sorted(measured, key=lambda k: TIERS.index(k) if k in TIERS else len(TIERS)):
            rate = measured[key]
            m = record["memory"][key]
            first = record["first_batch"][key]["warm_s"]
            label = key.replace("forebay", "Forebay").replace("optimized torch", "Optimised PyTorch")
            label = label.replace("upstream default", "Original loader") + _settings(record, key)
            ratio = f"{rate / rates[OPTIMIZED]:.2f}×" if key in TIERS and rates.get(OPTIMIZED) else "—"
            rows.append(f"| {label} | {_rate(rate)} | {ratio} | {m['ram_added_gb']:.2f} GiB | "
                        f"{vram_added(record, key, ' GiB')} | {first:.2f} s |")
    return rows


def tabs(tables: list[list[str]]) -> str:
    """Use the same tab labels across pages so Material remembers the reader's machine."""
    return "\n\n".join(f'=== "{label}"\n\n' + "\n".join("    " + line if line else "" for line in table)
                         for label, table in zip(LABELS, tables, strict=True))


def replace_block(path: Path, name: str, content: str) -> None:
    text = path.read_text()
    start, end = f"<!-- zoo:{name} -->", f"<!-- /zoo:{name} -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    path.write_text(before + start + "\n\n" + content + "\n\n" + end + after)


def replace_table(path: Path, name: str, tables: list[list[str]]) -> None:
    replace_block(path, name, tabs(tables))


def highlights(results: dict, workloads: dict[str, str], base: str) -> list[str]:
    """Use the same measured rates and unrounded ratios on the homepage and GitHub."""
    rows = ["| Workload | Optimised PyTorch | Forebay default | Tuned | Primed |", "|---|---:|---:|---:|---:|"]
    for name, label in workloads.items():
        rates = results[name]["samples_per_s"]
        baseline = rates[OPTIMIZED]
        cells = [f"[{label}]({base.format(name=name)}#throughput)", _rate(baseline)]
        for key in TIERS[2:]:
            rate = rates.get(key)
            cells.append(f"{_rate(rate)} ({rate / baseline:.2f}×)" if rate is not None else "—")
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def collect(paths: list[str]) -> dict[str, dict]:
    return {k: v for path in paths for k, v in load(path).items()}


def write_docs(a100: dict, local: dict, full: dict) -> None:
    """Keep the entry and summary tables on the same runs."""
    local = {**local, **full}
    examples = DOCS / "examples"
    names = re.findall(r"^\| \[(\w+)\]\(", (examples / "index.md").read_text(), re.MULTILINE)
    if not a100 or not local or set(names) != (set(a100) | set(local)) - {"t2v_wan latents"}:
        raise ValueError("Supply results for every example before rewriting the tables")
    for records, gpu in ((a100, "A100"), (local, "2060 SUPER")):
        if any(b.get("gpu") and gpu not in b["gpu"] for b in records.values()):
            raise ValueError(f"Expected results measured on {gpu}")
    machines = (a100, local)
    workloads = {
        "image_cls_timm": "ImageNet classification (timm)",
        "clip_wds": "CLIP pretraining (WebDataset)",
        "detection_yolo": "YOLO detection (LVIS)",
        "flow_raft": "Optical flow (RAFT)",
        "landmarks_rwsa": "Face landmarks (WFLW)",
    }
    desktop_workloads = {"medical_monai": "MONAI patches", "cinic10_lance": "CINIC-10 images"}
    if desktop_workloads.keys() <= full.keys():
        rows = highlights(full, desktop_workloads, "https://forebay.readthedocs.io/en/latest/examples/{name}/")
        for page in (DOCS.parent / "README.md", DOCS / "index.md"):
            replace_block(page, "desktop", "\n".join(rows))
    replace_table(DOCS / "index.md", "highlights",
                  [highlights(results, workloads, "examples/{name}.md") for results in machines])
    for name in names:
        tables = []
        for results in machines:
            if name not in results:
                tables.append(["No measurement is available for this machine."])
                continue
            desktop = results is local
            machine = "Ryzen 5 3600 with an RTX 2060 SUPER" if desktop else "A100 40 GB with 16 CPU cores"
            duration = "20 s" if desktop and name in full else "8 s (quick run)"
            note = f"{machine}. Each repeat ran for at least {duration}."
            if name == "s2v_talkverse":
                note += (" The 720 bucket ran out of GPU memory, so this run uses fasttalk-480." if desktop
                         else " This run uses fasttalk-720 with CPU decoding.")
            tables.append([note, "", *entry_table(results[name], results.get(name + " latents"))])
        replace_table(examples / f"{name}.md", "rates", tables)

    ratios = []
    for results in machines:
        rows = ["| Example | Forebay default | Forebay tuned | Forebay primed |", "|---|---:|---:|---:|"]
        for name in names:
            rates = results.get(name, {}).get("samples_per_s", {})
            cells = [f"[{name}]({name}.md#throughput)"]
            for key in TIERS[2:]:
                cells.append(f"{rates[key] / rates[OPTIMIZED]:.2f}×" if key in rates and rates.get(OPTIMIZED) else "—")
            rows.append("| " + " | ".join(cells) + " |")
        ratios.append(rows)
    replace_table(examples / "index.md", "ratios", ratios)

    summary = DOCS / "performance" / "index.md"
    for metric in ("rates", "memory"):
        tables = []
        for results in machines:
            table = ["| Workload | Original | Optimised PyTorch | Forebay default | Forebay tuned | Forebay primed |",
                     "|---|---:|---:|---:|---:|---:|"]
            for name in names:
                record = results.get(name, {})
                cells = [f"[{name}](../examples/{name}.md#throughput)"]
                for key in TIERS:
                    rate = record.get("samples_per_s", {}).get(key)
                    if rate is None:
                        cells.append("—")
                    elif metric == "rates":
                        cells.append(_rate(rate))
                    else:
                        m = record["memory"][key]
                        first = record["first_batch"][key]["warm_s"]
                        cells.append(f"{m['ram_added_gb']:.2f} / {vram_added(record, key)} / {first:.2f}")
                table.append("| " + " | ".join(cells) + " |")
            tables.append(table)
        replace_table(summary, metric, tables)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="+", help="run directories; an entry in a later run replaces the earlier one")
    ap.add_argument("--local", nargs="+", help="Ryzen quick runs in chronological order")
    ap.add_argument("--full-local", nargs="+", default=[], help="Ryzen full runs")
    ap.add_argument("--write", action="store_true", help="rewrite both machine tabs in the docs")
    a = ap.parse_args(argv)
    res = collect(a.run_dir)
    if (a.local or a.full_local) and not a.write:
        ap.error("--local and --full-local require --write")
    if a.write:
        if not a.local:
            ap.error("--write needs both A100 runs and --local runs")
        write_docs(res, collect(a.local), collect(a.full_local))
        return 0
    if not res:
        print(f"{a.run_dir}: no ZOOBENCH results", file=sys.stderr)
        return 1
    any_b = next(iter(res.values()))
    print(f"<!-- {len(res)} entries from {', '.join(a.run_dir)}; GPU {any_b.get('gpu')}, {any_b.get('cpus')} CPUs, memory "
          f"{any_b.get('memory_method')} -->\n")
    print("\n".join(throughput(res, {})) + "\n")
    print("\n".join(memory(res)) + "\n")
    for name, b in res.items():
        print(f"### {name}\n\n" + "\n".join(entry_table(b)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
