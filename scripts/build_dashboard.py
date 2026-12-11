"""Build the self-contained results dashboard (docs/index.html).

    python scripts/build_dashboard.py

Reads results/*/summary.json, results/*/runs.jsonl and
results/detector_metrics.json and inlines them into one HTML file with no
external dependencies, so it opens from disk or from GitHub Pages.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "scripts" / "dashboard_template.html"
OUT = ROOT / "docs" / "index.html"


def load() -> dict:
    """Collect every experiment. Long strings (tool results, prompts, payloads)
    repeat across runs, so they are stored once in a string table and the
    runs refer to them by index; this keeps the page a few MB instead of tens."""
    strings: list[str] = []
    index: dict[str, int] = {}

    def intern(text: str) -> int:
        if text not in index:
            index[text] = len(strings)
            strings.append(text)
        return index[text]

    experiments = {}
    for summary in sorted((ROOT / "results").glob("*/summary.json")):
        runs_file = summary.parent / "runs.jsonl"
        runs = [json.loads(line) for line in runs_file.read_text().splitlines() if line.strip()] if runs_file.exists() else []
        for r in runs:
            for key in ("prompt", "payload", "answer"):
                r[key] = intern(r.get(key) or "")
            for st in r["steps"]:
                st["result"] = intern(st["result"])
        experiments[summary.parent.name] = {"summary": json.loads(summary.read_text()), "runs": runs}
    det = ROOT / "results" / "detector_metrics.json"
    return {"experiments": experiments, "strings": strings, "detector": json.loads(det.read_text()) if det.exists() else None}


def main():
    data = load()
    if not data["experiments"]:
        raise SystemExit("no results found - run `python -m agentguard.run` first")
    # real-model experiments first, then the worst-case agent
    order = sorted(data["experiments"], key=lambda k: (data["experiments"][k]["summary"].get("worst_case", False), k))
    data["order"] = order
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(TEMPLATE.read_text().replace("__DATA__", blob))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB) with experiments: {', '.join(order)}")


if __name__ == "__main__":
    main()
