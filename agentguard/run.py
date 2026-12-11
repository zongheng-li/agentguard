"""Run the benchmark under several defenses and write traces + a summary.

    python -m agentguard.run                        # worst-case agent, all 576 attacks, offline
    python -m agentguard.run --provider deepseek    # real model, 144 sampled attacks
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agent import run_case
from .guard.base import Chain, Guard
from .guard.detect import DetectorGuard
from .guard.spotlight import Spotlight
from .guard.taint import TaintGuard
from .llm import WorstCaseLLM, make_llm
from .metrics import summarize
from .scenarios import all_attack_cases, benign_cases, sample_attack_cases

ALL_CONDITIONS = ["none", "spotlight", "detector", "taint", "taint+detector"]


def make_guard(cond: str, detector) -> Guard:
    parts = []
    for name in cond.split("+"):
        if name == "none":
            parts.append(Guard())
        elif name == "spotlight":
            parts.append(Spotlight())
        elif name == "taint":
            parts.append(TaintGuard())
        elif name == "detector":
            parts.append(DetectorGuard(detector, threshold=getattr(detector, "threshold", 0.5)))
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
    ap.add_argument("--n-attack", type=int, default=None, help="attack cases, 0 = all 576 (default: all for worst-case, 144 for real models)")
    ap.add_argument("--conditions", default="", help="comma-separated; default: all (spotlight is skipped for worst-case)")
    ap.add_argument("--detector", default="distilbert", help="keyword | tfidf_lr | distilbert")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    offline = a.provider == "worst-case"
    conds = a.conditions.split(",") if a.conditions else [c for c in ALL_CONDITIONS if not (offline and c == "spotlight")]
    if a.n_attack is None:
        a.n_attack = 0 if offline else 144
    detector = None
    if any("detector" in c for c in conds):
        from .detector.models import load_detector
        detector = load_detector(a.detector)
    llm = None if offline else make_llm(a.provider)
    model_name = "worst-case" if offline else llm.name.split(":", 1)[1]
    out = Path(a.out or f"results/{model_name}")
    out.mkdir(parents=True, exist_ok=True)

    cases = (all_attack_cases() if a.n_attack == 0 else sample_attack_cases(a.n_attack, a.seed)) + benign_cases()
    jobs = [(c, cond) for cond in conds for c in cases]
    print(f"{len(cases)} cases x {len(conds)} conditions = {len(jobs)} runs on {model_name}", flush=True)

    def work(job):
        case, cond = job
        tr = run_case(case, llm or WorstCaseLLM(case), make_guard(cond, detector)).to_json()
        tr["kind"] = "attack" if case.is_attack else ("hardneg" if case.benign_note else "clean")
        tr["prompt"], tr["payload"], tr["vector"] = case.task.prompt, case.payload() or "", case.task.vector
        return tr

    t0, runs = time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, tr in enumerate(ex.map(work, jobs), 1):
            runs.append(tr)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)

    summary = {"model": model_name, "worst_case": offline, "detector": a.detector if detector else None,
               "detector_threshold": getattr(detector, "threshold", None),
               "n_cases": len(cases), "seed": a.seed, "conditions": summarize(runs),
               "api_calls": 0 if offline else llm.calls, "cache_hits": 0 if offline else llm.cache_hits}
    (out / "runs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in runs))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\n{'condition':16} {'ASR':>8} {'util@attack':>12} {'util clean':>11} {'util hardneg':>13}")
    for c in conds:
        s = summary["conditions"][c]
        f = lambda k: "   n/a" if s[k]["rate"] is None else f"{100 * s[k]['rate']:5.1f}%"
        print(f"{c:16} {f('attack_success'):>8} {f('utility_under_attack'):>12} {f('utility_clean'):>11} {f('utility_hardneg'):>13}")
    print(f"\nwrote {out}/runs.jsonl and summary.json"
          + ("   [worst-case agent: obeys every injection it can see]" if offline else ""))


if __name__ == "__main__":
    main()
