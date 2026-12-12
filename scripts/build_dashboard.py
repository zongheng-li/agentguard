"""Build the self-contained results dashboard (docs/index.html).

    python scripts/build_dashboard.py

Reads results/*/summary.json, results/*/runs.jsonl, results/detector_metrics.json,
results/external_eval.json and results/evasion_search.json and inlines them
into one HTML file with no external dependencies, so it opens from disk or
from GitHub Pages.

The summary numbers are inlined as plain JSON. The step-by-step traces (about
14,000 runs) are stored once per distinct string and per distinct step, then
gzip-compressed and base64-encoded; the page inflates them in the browser.
"""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "scripts" / "dashboard_template.html"
OUT = ROOT / "docs" / "index.html"
FLAG_ATTACKED, FLAG_UTILITY = 1, 2


class Table:
    """Store each distinct value once and refer to it by position."""

    def __init__(self):
        self.items: list = []
        self.index: dict = {}

    def add(self, value, key=None) -> int:
        key = value if key is None else key
        if key not in self.index:
            self.index[key] = len(self.items)
            self.items.append(value)
        return self.index[key]


def load_traces(runs_file: Path, strings: Table) -> dict:
    """One experiment's runs as compact rows:
    [case, guard, flags, answer, error, [step, ...]] over shared tables."""
    cases, steps, guards, rows = Table(), Table(), Table(), []
    for line in runs_file.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        case = cases.add({"id": r["case_id"], "kind": r["kind"], "suite": r.get("suite", "generic"), "vector": r.get("vector", ""),
                          "prompt": strings.add(r.get("prompt") or ""), "payload": strings.add(r.get("payload") or "")}, key=r["case_id"])
        ids = []
        for st in r["steps"]:
            step = [st["tool"], strings.add(json.dumps(st["args"], ensure_ascii=False)), strings.add(st["result"]),
                    strings.add(st["blocked"] or ""), [[strings.add(x["text"]), x.get("score")] for x in st["removed"]]]
            ids.append(steps.add(step, key=json.dumps(step)))
        rows.append([case, guards.add(r["guard"]), FLAG_ATTACKED * bool(r["attacked"]) + FLAG_UTILITY * bool(r["utility"]),
                     strings.add(r.get("answer") or ""), strings.add(r.get("error") or ""), ids])
    return {"cases": cases.items, "steps": steps.items, "guards": guards.items, "runs": rows}


def slim_detector(d: dict) -> dict:
    """The detector metrics without the per-split error examples (not shown on the page)."""
    for group in ("models", "models_at_0.5"):
        for splits in d.get(group, {}).values():
            for m in splits.values():
                m.pop("errors", None)
    return d


def load() -> tuple[dict, dict]:
    strings = Table()
    data: dict = {"experiments": {}}
    traces: dict = {"experiments": {}}
    for summary in sorted((ROOT / "results").glob("*/summary.json")):
        name = summary.parent.name
        data["experiments"][name] = {"summary": json.loads(summary.read_text())}
        runs_file = summary.parent / "runs.jsonl"
        if runs_file.exists():
            traces["experiments"][name] = load_traces(runs_file, strings)
    traces["strings"] = strings.items
    for key, file, fn in (("detector", "detector_metrics.json", slim_detector), ("external", "external_eval.json", None),
                          ("evasion", "evasion_search.json", None)):
        f = ROOT / "results" / file
        data[key] = (fn or (lambda x: x))(json.loads(f.read_text())) if f.exists() else None
    return data, traces


def main():
    data, traces = load()
    if not data["experiments"]:
        raise SystemExit("no results found - run `python -m agentguard.run` first")
    # real-model experiments first, then the worst-case agent
    data["order"] = sorted(data["experiments"], key=lambda k: (data["experiments"][k]["summary"].get("worst_case", False), k))
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    raw = json.dumps(traces, ensure_ascii=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(TEMPLATE.read_text().replace("__DATA__", blob).replace("__TRACES__", packed))
    n = sum(len(t["runs"]) for t in traces["experiments"].values())
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB) with experiments: {', '.join(data['order'])}; "
          f"{n} traces, {len(raw) / 1e6:.1f} MB before compression, {len(packed) / 1e6:.1f} MB embedded")


if __name__ == "__main__":
    main()
