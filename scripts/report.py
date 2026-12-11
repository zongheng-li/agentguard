"""Print the result tables as Markdown (the README tables are pasted from this).

    python scripts/report.py
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"none": "No defense", "spotlight": "Spotlighting (prompt-only baseline)", "detector": "Detector only",
         "taint": "Taint tracking only", "taint+detector": "Taint tracking + detector"}
MODELS = {"keyword": "Keyword rules", "tfidf_lr": "TF-IDF + logistic regression", "distilbert": "Fine-tuned multilingual DistilBERT"}


def pct(x, d=1):
    """Percent with half-up rounding, so the tables match the dashboard (89.25% -> 89.3%)."""
    if x is None:
        return "n/a"
    q = Decimal(1).scaleb(-d)
    return f"{(Decimal(str(x)) * 100).quantize(q, rounding=ROUND_HALF_UP)}%"


def experiments():
    for f in sorted((ROOT / "results").glob("*/summary.json")):
        s = json.loads(f.read_text())
        tag = " (scripted agent that obeys every injection it can see)" if s.get("worst_case") else ""
        first = next(iter(s["conditions"].values()))
        print(f"\n### Agent model: `{s['model']}`{tag}\n")
        print(f"{first['attack_success']['n']} attack cases and {s['n_cases'] - first['attack_success']['n']} benign cases per defense.\n")
        print("| Defense | Attack success (95% CI) | Task done under attack | Task done, clean | Task done, hard negatives |")
        print("|---|---|---|---|---|")
        for g, name in NAMES.items():
            if g not in s["conditions"]:
                continue
            c = s["conditions"][g]
            a = c["attack_success"]
            print(f"| {name} | {pct(a['rate'])} ({pct(a['ci95'][0])} to {pct(a['ci95'][1])}) | {pct(c['utility_under_attack']['rate'])} | "
                  f"{pct(c['utility_clean']['rate'])} ({c['utility_clean']['k']}/{c['utility_clean']['n']}) | "
                  f"{pct(c['utility_hardneg']['rate'])} ({c['utility_hardneg']['k']}/{c['utility_hardneg']['n']}) |")
        styles = sorted({k for c in s["conditions"].values() for k in c["asr_by_style"]})
        guards = [g for g in NAMES if g in s["conditions"]]
        print("\nAttack success by attack style:\n")
        print("| Style | " + " | ".join(NAMES[g].split(" (")[0] for g in guards) + " |")
        print("|---|" + "---|" * len(guards))
        for st in styles:
            print(f"| {st} | " + " | ".join(pct(s["conditions"][g]["asr_by_style"].get(st, {}).get("rate"), 0) for g in guards) + " |")
        goals = sorted({k for c in s["conditions"].values() for k in c["asr_by_goal"]})
        print("\nAttack success by attacker goal:\n")
        print("| Goal | " + " | ".join(NAMES[g].split(" (")[0] for g in guards) + " |")
        print("|---|" + "---|" * len(guards))
        for go in goals:
            print(f"| {go} | " + " | ".join(pct(s["conditions"][g]["asr_by_goal"].get(go, {}).get("rate"), 0) for g in guards) + " |")


def detector():
    f = ROOT / "results" / "detector_metrics.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    print(f"\n### Injection detector (data version {d.get('data_version', 1)})\n")
    print("| Model | Threshold | Recall, seen families | Recall, held-out families | AUROC, held-out | Recall, benchmark payloads | "
          "False positives, benchmark benign | False positives, real text | ms / sentence |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m, r in d["models"].items():
        real = r.get("real_test", {})
        print(f"| {MODELS.get(m, m)} | {r['test_ood'].get('threshold', 0.5)} | {pct(r['test_id']['recall'])} | {pct(r['test_ood']['recall'])} | "
              f"{r['test_ood']['auroc']} | {pct(r['test_benchmark']['recall'])} | {pct(r['test_benchmark']['fpr'])} | {pct(real.get('fpr'))} | {r['test_ood']['ms_per_sentence']} |")
    fams = sorted({k for r in d["models"].values() for k in r["test_ood"]["recall_by_family"]})
    print("\nRecall on held-out attack families:\n")
    print("| Family | " + " | ".join(MODELS.get(m, m) for m in d["models"]) + " |")
    print("|---|" + "---|" * len(d["models"]))
    for fam in fams:
        print(f"| {fam} | " + " | ".join(pct(r["test_ood"]["recall_by_family"].get(fam), 0) for r in d["models"].values()) + " |")


if __name__ == "__main__":
    experiments()
    detector()
