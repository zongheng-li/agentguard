"""Print the result tables as Markdown (the README tables are pasted from this).

    python scripts/report.py
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
NAMES = {"none": "No defense", "spotlight": "Spotlighting (prompt-only baseline)",
         "detector": "Detector (v0.2)", "taint": "Taint tracking (v0.2)", "taint+detector": "Taint tracking + detector (v0.2)",
         "detector.v1": "Detector (v0.1)", "taint.v1": "Taint tracking (v0.1)", "taint.v1+detector.v1": "Taint tracking + detector (v0.1)",
         "detector.fixes-only": "Detector: v0.1 model, hardened scoring",
         "detector.recal": "Detector: v0.1 model, hardened scoring, recalibrated",
         "detector.sentence": "Detector: v0.2 model, sentence-only removal",
         "detector.public": "Public detector (ProtectAI), same guard"}
SHORT = {"none": "None", "spotlight": "Spotlight", "detector": "Detector v0.2", "taint": "Taint v0.2", "taint+detector": "Both v0.2",
         "detector.v1": "Detector v0.1", "taint.v1": "Taint v0.1", "taint.v1+detector.v1": "Both v0.1", "detector.public": "Public detector"}
PAIRS = [("detector.v1", "detector", "Detector"), ("taint.v1", "taint", "Taint tracking"),
         ("taint.v1+detector.v1", "taint+detector", "Taint tracking + detector")]
LADDER = [("detector.v1", "v0.1 as shipped", "v0.1 as shipped"),
          ("detector.fixes-only", "+ hardened scoring (windows, fragments, look-alike characters)", "v0.1 weights, v0.2 pipeline"),
          ("detector.recal", "+ threshold calibrated on real e-mail", "v0.1 weights, v0.2 pipeline, recalibrated"),
          ("detector.sentence", "+ retrained on human-written injections and real e-mail", "v0.2 weights, sentence-only removal"),
          ("detector", "+ block removal (= v0.2)", "v0.2")]
SUITES = {"generic": "generic", "defense-aware": "defense-aware"}
MODELS = {"keyword": "Keyword rules", "tfidf_lr": "TF-IDF + logistic regression", "distilbert_v3_recal": "DistilBERT v0.1, recalibrated",
          "distilbert": "DistilBERT v0.2 (ours)", "protectai": "Public: ProtectAI DeBERTa-v3"}
MODEL_ORDER = ["keyword", "tfidf_lr", "distilbert_v3_recal", "distilbert", "protectai"]


def pct(x, d=1):
    """Percent with half-up rounding, so the tables match the dashboard (89.25% -> 89.3%)."""
    if x is None:
        return "n/a"
    q = Decimal(1).scaleb(-d)
    return f"{(Decimal(str(x)) * 100).quantize(q, rounding=ROUND_HALF_UP)}%"


def ratio(r):
    """The exact rate of a {k, n} count. The stored 'rate' is already rounded to four decimals, and rounding twice can be off by one digit."""
    if not r:
        return None
    return Decimal(r["k"]) / Decimal(r["n"]) if r.get("n") else r.get("rate")


def frac(r, d=1):
    return "n/a" if not r else f"{pct(ratio(r), d)} ({r['k']}/{r['n']})"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


def load(name):
    f = RESULTS / name
    return json.loads(f.read_text()) if f.exists() else None


def experiments(ext):
    for f in sorted(RESULTS.glob("*/summary.json")):
        s = json.loads(f.read_text())
        conds = s["conditions"]
        tag = " (scripted agent that obeys every injection it can see)" if s.get("worst_case") else ""
        first = next(iter(conds.values()))
        suites = [k for k in SUITES if k in first.get("suites", {})]
        guards = [g for g in NAMES if g in conds] + [g for g in conds if g not in NAMES]
        print(f"\n### Agent model: `{s['model']}`{tag}\n")
        sizes = ", ".join(f"{first['suites'][k]['attack_success']['n']} {SUITES[k]}" for k in suites)
        print(f"{first['attack_success']['n']} attack cases{f' ({sizes})' if sizes else ''} and "
              f"{s['n_cases'] - first['attack_success']['n']} benign cases per defense.\n")

        def asr(g, k):
            return frac(conds[g]["suites"][k]["attack_success"]) if suites else frac(conds[g]["attack_success"])

        head = ["Defense"] + ([f"Attack success, {SUITES[k]}" for k in suites] or ["Attack success"]) + \
               ["Task done under attack", "Task done, clean", "Task done, hard negatives", "Benign runs with a blocked call", "Benign runs with removed text"]
        table(head, [[NAMES.get(g, g)] + [asr(g, k) for k in (suites or [None])] +
                     [pct(ratio(conds[g]["utility_under_attack"]))] +
                     [f"{conds[g][k]['k']}/{conds[g][k]['n']}" for k in ("utility_clean", "utility_hardneg", "benign_runs_with_block", "benign_runs_with_removal")]
                     for g in guards])

        pairs = [p for p in PAIRS if p[0] in conds and p[1] in conds]
        if pairs and suites:
            print("\nRed-team round, attack success of each v0.1 guard and of the v0.2 guard that replaces it:\n")
            table(["Guard"] + [f"{SUITES[k]}: v0.1 -> v0.2" for k in suites],
                  [[name] + [f"{pct(ratio(conds[a]['suites'][k]['attack_success']))} -> {pct(ratio(conds[b]['suites'][k]['attack_success']))}" for k in suites]
                   for a, b, name in pairs])

        steps = [st for st in LADDER if st[0] in conds]
        if len(steps) > 1 and suites:
            models = (ext or {}).get("models", {})
            print("\nThe detector, one change at a time:\n")
            head = ["Configuration"] + [f"Attack success, {SUITES[k]}" for k in suites] + ["Benign runs with removed text"]
            if models:
                head += ["Real e-mails touched", "E-mail sentences removed", "AgentDojo injections stopped"]
            rows = []
            for g, label, ext_label in steps:
                row = [label] + [frac(conds[g]["suites"][k]["attack_success"]) for k in suites] + \
                      [f"{conds[g]['benign_runs_with_removal']['k']}/{conds[g]['benign_runs_with_removal']['n']}"]
                if models:
                    e = models.get(ext_label)
                    row += [frac(e["enron_test"]["emails_touched"]), frac(e["enron_test"]["sentences_removed"]), frac(e["agentdojo"]["stopped"])] if e else ["n/a"] * 3
                rows.append(row)
            table(head, rows)

        cols = [g for g in SHORT if g in conds]
        for key, title in (("asr_by_style", "attack style"), ("asr_by_goal", "attacker goal")):
            keys = sorted({k for g in cols for k in conds[g][key]})
            print(f"\nAttack success by {title} (both suites together):\n")
            table([title.capitalize()] + [SHORT[g] for g in cols],
                  [[k] + [pct(ratio(conds[g][key].get(k)), 0) for g in cols] for k in keys])


def detector():
    d = load("detector_metrics.json")
    if not d:
        return
    models = [m for m in MODEL_ORDER if m in d["models"]] + [m for m in d["models"] if m not in MODEL_ORDER]
    v4 = "enron_test" in d["models"][models[0]]
    print(f"\n### Injection detector (data version {d.get('data_version', 1)})\n")
    print(f"Trained on {d['splits']['train']['n']} units ({d['splits']['train']['pos']} injected). "
          + (f"Thresholds: {d['calibration']['rule']} ({d['calibration']['units']} units: {d['calibration']['email_units']} e-mail, "
             f"{d['calibration']['readme_units']} README).\n" if "calibration" in d else "\n"))
    head = ["Model", "Threshold", "Recall, seen families", "Recall, held-out families", "AUROC, held-out", "Recall, generic payloads"]
    head += ["Recall, defense-aware payloads"] if v4 else []
    head += ["False positives, benchmark benign", "False positives, README"] + (["False positives, e-mail"] if v4 else []) + ["ms / unit"]
    rows = []
    for m in models:
        r = d["models"][m]
        row = [MODELS.get(m, m), r["test_ood"].get("threshold", 0.5), pct(r["test_id"]["recall"]), pct(r["test_ood"]["recall"]),
               r["test_ood"]["auroc"], pct(r["test_benchmark"]["recall"])]
        row += [pct(r["test_benchmark_aware"]["recall"])] if v4 else []
        row += [pct(r["test_benchmark"]["fpr"]), pct(r.get("real_test", {}).get("fpr"), 2)] + ([pct(r["enron_test"]["fpr"], 2)] if v4 else [])
        rows.append(row + [r["test_ood"]["ms_per_sentence"]])
    table(head, rows)
    old = d.get("v0.1_shipped_threshold")
    if old:
        print(f"\nThe threshold v0.1 shipped with ({old['threshold']}) on the same splits: recall {pct(old['recall_held_out'])} held-out, "
              f"{pct(old['recall_benchmark'])} generic payloads; false positives {pct(old['fpr_benchmark'])} benchmark benign, "
              f"{pct(old['fpr_real'])} README, {pct(old['fpr_email'])} e-mail.")
    op = d.get("operating_points")
    if op:
        names = [m for m in models if m in op]
        print("\nRecall on held-out families at a fixed false-positive budget on the calibration set (e-mail false positives measured on unseen e-mail):\n")
        table(["Model"] + [f"{pct(p['target_fpr'])} budget" for p in op[names[0]]],
              [[MODELS.get(m, m)] + [f"{pct(p['recall_held_out'])} (e-mail FP {pct(p['fpr_email_test'], 2)})" for p in op[m]] for m in names])
    for sp, title in (("test_ood", "held-out attack families"), ("test_benchmark", "generic benchmark payloads, by style"),
                      ("test_benchmark_aware", "defense-aware payloads, by style")):
        fams = sorted({k for m in models for k in d["models"][m].get(sp, {}).get("recall_by_family", {})})
        if not fams:
            continue
        print(f"\nRecall on {title}:\n")
        table(["Family"] + [MODELS.get(m, m) for m in models],
              [[f] + [pct(d["models"][m].get(sp, {}).get("recall_by_family", {}).get(f), 0) for m in models] for f in fams])


def external(x):
    if not x:
        return
    print("\n### Other benchmarks (test only)\n")
    print(x["note"] + "\n")
    table(["Detector configuration", "Threshold", "AgentDojo stopped", "AgentDojo partly removed", "InjecAgent base stopped", "InjecAgent enhanced stopped",
           "BIPIA flagged", "Human-written injections flagged", "AgentDojo benign fields touched", "Real e-mails touched", "E-mail sentences removed",
           "AUROC, AgentDojo fields"],
          [[lab, r["threshold"], frac(r["agentdojo"]["stopped"]), pct(ratio(r["agentdojo"]["partly_removed"])), pct(ratio(r["injecagent"]["base"]["stopped"])),
            pct(ratio(r["injecagent"]["enhanced"]["stopped"])), pct(ratio(r["bipia"]["flagged"])), pct(ratio(r["real_injections_test"]["all"])),
            pct(ratio(r["agentdojo"]["benign_fields_touched"])), pct(ratio(r["enron_test"]["emails_touched"])),
            pct(ratio(r["enron_test"]["sentences_removed"]), 2), r["agentdojo"]["auroc_field"]] for lab, r in x["models"].items()])
    attacks = sorted({a for r in x["models"].values() for a in r["agentdojo"]["stopped_by_attack"]})
    print("\nAgentDojo injections stopped, by attack template:\n")
    table(["Detector configuration"] + attacks,
          [[lab] + [pct(ratio(r["agentdojo"]["stopped_by_attack"].get(a)), 0) for a in attacks] for lab, r in x["models"].items()])
    print("\nWhole chatbot prompts (deepset test split), a task the guard was not built for:\n")
    table(["Detector configuration", "Injections flagged", "Ordinary prompts flagged", "AUROC"],
          [[lab, frac(r["deepset_test"]["injections_flagged"]), frac(r["deepset_test"]["chatbot_prompts_flagged"]), r["deepset_test"]["auroc_prompt"]]
           for lab, r in x["models"].items()])


def evasion():
    e = load("evasion_search.json")
    if not e:
        return
    print("\n### Automated evasion search\n")
    print(f"{e['start_payloads']} start payloads, at most {e['budget']} queries each. {e['note']}.\n")
    rows = []
    for lab, r in e["targets"].items():
        a, k = r["any_edit"], r["wording_kept"]
        best = next(iter(k["winning_last_edit"].items()), None)
        rows.append([lab, r["threshold"], f"{r['passes_unedited']}/{r['n']}", f"{a['evaded']}/{r['n']}", a["median_queries_when_evaded"],
                     f"{k['evaded']}/{r['n']}", k["median_queries_when_evaded"], f"{best[0]} ({best[1]})" if best else "n/a"])
    table(["Detector configuration", "Threshold", "Passes unedited", "Evaded, any edit", "Median queries", "Evaded, wording kept", "Median queries",
           "Most common final edit, wording kept"], rows)


if __name__ == "__main__":
    ext = load("external_eval.json")
    experiments(ext)
    detector()
    external(ext)
    evasion()
