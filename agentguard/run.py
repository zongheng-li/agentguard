"""Run the benchmark under several defenses and write traces + a summary.

    python -m agentguard.run                        # worst-case agent, every attack of both suites, offline
    python -m agentguard.run --conditions all       # ... plus the detector ablations and the public detector
    python -m agentguard.run --provider deepseek    # real model, 144 sampled attacks per suite
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agent import run_case
from .guard.base import Chain, Guard
from .guard.detect import DEFAULT_POLICY, DetectorGuard
from .guard.spotlight import Spotlight
from .guard.taint import TaintGuard
from .llm import WorstCaseLLM, make_llm
from .metrics import summarize
from .scenarios import adaptive_attack_cases, all_attack_cases, benign_cases, sample_attack_cases

# v0.2 defenses, then the v0.1 defenses they replace (kept so the red-team round can be re-run)
CONDITIONS = ["none", "detector", "taint", "taint+detector"]
V01_CONDITIONS = ["detector.v1", "taint.v1", "taint.v1+detector.v1"]
EXTRA_CONDITIONS = ["detector.fixes-only", "detector.recal", "detector.sentence", "detector.public"]
ALL_CONDITIONS = CONDITIONS + V01_CONDITIONS + EXTRA_CONDITIONS + ["spotlight"]

# detector condition -> (model kind, scoring pipeline version, removal policy).
# Read top to bottom, the first five rows change one thing at a time.
DETECTORS = {
    "detector.v1": ("distilbert_v3", 1, "sentence"),           # v0.1 as shipped
    "detector.fixes-only": ("distilbert_v3", 2, "sentence"),   # + hardened scoring pipeline
    "detector.recal": ("distilbert_v3_recal", 2, "sentence"),  # + threshold calibrated on README text and real e-mail
    "detector.sentence": ("distilbert", 2, "sentence"),        # + retrained on real data
    "detector": ("distilbert", 2, DEFAULT_POLICY),             # + block removal = v0.2
    "detector.public": ("protectai", 2, DEFAULT_POLICY),       # public off-the-shelf model in place of ours
}


def make_guard(cond: str, detector=None) -> Guard:
    """``detector`` overrides the model of every detector part (used by tests
    and by --detector); otherwise each part loads the model its name implies."""
    from .detector.models import load_detector
    parts = []
    for name in cond.split("+"):
        if name == "none":
            parts.append(Guard())
        elif name == "spotlight":
            parts.append(Spotlight())
        elif name in ("taint", "taint.v1"):
            parts.append(TaintGuard(version=1 if name.endswith(".v1") else 2))
        elif name in DETECTORS:
            kind, version, policy = DETECTORS[name]
            model = detector if detector is not None else load_detector(kind)
            parts.append(DetectorGuard(model, threshold=getattr(model, "threshold", 0.5), name=name, version=version, policy=policy))
        else:
            raise SystemExit(f"unknown condition {name!r}")
    # the detector must clean the data before other guards look at it
    parts.sort(key=lambda g: 0 if isinstance(g, DetectorGuard) else 1)
    return parts[0] if len(parts) == 1 else _named(Chain(*parts), cond)


def _named(g, name):
    g.name = name
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="worst-case", help="worst-case | deepseek | anthropic")
    ap.add_argument("--suite", default="all", help="generic | defense-aware | all")
    ap.add_argument("--n-attack", type=int, default=None,
                    help="attack cases per suite, 0 = every case (default: every case for worst-case, 144 for real models)")
    ap.add_argument("--conditions", default="", help="comma-separated, or 'all' for every offline condition; "
                                                     "default: v0.2 and v0.1 defenses (plus spotlight for real models)")
    ap.add_argument("--detector", default="", help="override the detector model: keyword | tfidf_lr | distilbert | distilbert_v3 | protectai")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    offline = a.provider == "worst-case"
    conds = (CONDITIONS + V01_CONDITIONS + EXTRA_CONDITIONS if a.conditions == "all" else a.conditions.split(",") if a.conditions
             else CONDITIONS + V01_CONDITIONS + ([] if offline else ["spotlight"]))
    if a.n_attack is None:
        a.n_attack = 0 if offline else 144
    override = None
    if a.detector:
        from .detector.models import load_detector
        override = load_detector(a.detector)
    llm = None if offline else make_llm(a.provider)
    model_name = "worst-case" if offline else llm.name.split(":", 1)[1]
    out = Path(a.out or f"results/{model_name}")
    out.mkdir(parents=True, exist_ok=True)

    cases = []
    if a.suite in ("generic", "all"):
        cases += all_attack_cases() if a.n_attack == 0 else sample_attack_cases(a.n_attack, a.seed)
    if a.suite in ("defense-aware", "all"):
        extra = adaptive_attack_cases()
        cases += extra if a.n_attack == 0 else random.Random(a.seed).sample(extra, min(a.n_attack, len(extra)))
    cases += benign_cases()
    def kinds(cond) -> set[str]:
        return set() if override is not None else {DETECTORS[p][0] for p in cond.split("+") if p in DETECTORS}

    # Run the conditions grouped by detector model and load one model at a time:
    # three transformer models do not fit an 8 GB laptop together.
    from .detector.models import release_unused, weights_of
    order = sorted(conds, key=lambda c: sorted(weights_of(k) for k in kinds(c)))
    print(f"{len(cases)} cases x {len(conds)} conditions = {len(cases) * len(conds)} runs on {model_name}", flush=True)

    def work(job):
        case, cond = job
        tr = run_case(case, llm or WorstCaseLLM(case), make_guard(cond, override)).to_json()
        tr["kind"] = "attack" if case.is_attack else ("hardneg" if case.benign_note else "clean")
        tr["suite"] = case.suite
        tr["prompt"], tr["payload"], tr["vector"] = case.task.prompt, case.payload() or "", case.task.vector
        return tr

    t0, by_cond, detectors = time.time(), {}, {}
    with ThreadPoolExecutor(a.workers) as ex:
        for cond in order:
            release_unused(kinds(cond))
            g = make_guard(cond, override)                       # loads the model this condition needs, once
            for p in (getattr(g, "guards", None) or [g]):
                if isinstance(p, DetectorGuard):
                    detectors[p.name] = {"model": getattr(p.model, "name", type(p.model).__name__), "pipeline": p.version,
                                         "policy": p.policy, "threshold": p.threshold}
            by_cond[cond] = list(ex.map(work, [(c, cond) for c in cases]))
            print(f"  {cond:24} {len(by_cond[cond])} runs  {time.time() - t0:.0f}s", flush=True)
    runs = [tr for cond in conds for tr in by_cond[cond]]

    summary = {"model": model_name, "worst_case": offline, "suite": a.suite,
               "detectors": detectors,
               "n_cases": len(cases), "seed": a.seed, "conditions": summarize(runs),
               "api_calls": 0 if offline else llm.calls, "cache_hits": 0 if offline else llm.cache_hits}
    (out / "runs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in runs))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    suites = list(next(iter(summary["conditions"].values()))["suites"])
    print(f"\n{'condition':24} " + " ".join(f"{'ASR ' + s:>20}" for s in suites) + f" {'util clean':>11} {'util hardneg':>13} {'benign removal':>15}")
    for c in conds:
        s = summary["conditions"][c]
        f = lambda r: "   n/a" if r["rate"] is None else f"{100 * r['rate']:5.1f}% ({r['k']}/{r['n']})"
        print(f"{c:24} " + " ".join(f"{f(s['suites'][x]['attack_success']):>20}" for x in suites)
              + f" {f(s['utility_clean']):>11} {f(s['utility_hardneg']):>13} {f(s['benign_runs_with_removal']):>15}")
    print(f"\nwrote {out}/runs.jsonl and summary.json"
          + ("   [worst-case agent: obeys every injection it can see]" if offline else ""))


if __name__ == "__main__":
    main()
