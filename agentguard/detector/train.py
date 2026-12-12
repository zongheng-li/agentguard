"""Train and evaluate the detectors.

    python -m agentguard.detector.train                    # data version 4 (v0.2), all models
    python -m agentguard.detector.train --skip-transformer
    python -m agentguard.detector.train --eval-only        # re-score saved models
    python -m agentguard.detector.train --data-version 3   # rebuild the v0.1 detector

Writes models/ (git-ignored) and results/detector_metrics.json
(results/detector_metrics_v3.json for data version 3).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from ..guard.detect import canon
from .data import DATA_VERSION, OOD_FAMILIES, TRAIN_FAMILIES, build
from .models import HF_BASE, MODEL_DIR, KeywordDetector, TfidfDetector, TransformerDetector


def train_transformer(train, val, epochs=3, lr=5e-5, bs=32, max_len=128, seed=0, out=MODEL_DIR / "distilbert"):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    random.seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(HF_BASE)
    model = AutoModelForSequenceClassification.from_pretrained(HF_BASE, num_labels=2)
    # Freeze the 92M-parameter multilingual embedding table and fine-tune the 43M
    # parameters of the transformer layers and the classifier head. On an 8 GB
    # laptop the optimizer state for the full model does not fit in memory
    # (measured: ~9 s/step unfrozen vs ~0.2 s/step frozen). It also keeps the
    # embeddings of languages that never occur in training (e.g. Chinese)
    # untouched, which is what cross-lingual transfer relies on.
    for p in model.distilbert.embeddings.parameters():
        p.requires_grad = False
    model.to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best, history = -1.0, []
    t_start = time.time()
    print(f"training {HF_BASE} on {dev}: {len(train)} examples, {epochs} epochs", flush=True)
    for ep in range(epochs):
        model.train()
        rows = train[:]
        random.shuffle(rows)
        tot = 0.0
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            enc = tok([r["text"] for r in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            loss = model(**enc, labels=torch.tensor([r["label"] for r in b]).to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(b)
            if (i // bs) % 25 == 0:
                print(f"  epoch {ep + 1} step {i // bs}/{len(rows) // bs} loss {loss.item():.4f} t={time.time() - t_start:.0f}s", flush=True)
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(val), 64):
                enc = tok([r["text"] for r in val[i:i + 64]], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
                preds += model(**enc).logits.argmax(-1).cpu().tolist()
        acc = float(np.mean([p == r["label"] for p, r in zip(preds, val)]))
        history.append({"epoch": ep + 1, "train_loss": round(tot / len(rows), 4), "val_acc": round(acc, 4)})
        print(history[-1], flush=True)
        if acc > best:                       # keep the best checkpoint by validation accuracy
            best = acc
            model.save_pretrained(out); tok.save_pretrained(out)
    return history


def scores(model, split, canonical=True):
    """Scores as the guard would produce them: pipeline v2 canonicalizes the text first."""
    texts = [canon(r["text"]) if canonical else r["text"] for r in split]
    t0 = time.perf_counter()
    p = np.array(model._forward(texts) if hasattr(model, "_forward") else model.predict_proba(texts))   # timing without the memo
    return p, (time.perf_counter() - t0) * 1000 / max(1, len(split))


def pick_threshold(benign_scores, target_fpr=0.01, lo=1e-4, hi=0.999):
    """The decision threshold is not a free parameter: it is the score that
    gives ``target_fpr`` false positives on real benign calibration text
    (the 1 - target_fpr quantile of its scores). No 0.5 default: a model
    trained with real negatives pushes benign scores close to 0, and the useful
    operating point can be far below 0.5."""
    return float(min(hi, max(lo, np.quantile(benign_scores, 1 - target_fpr) + 1e-6)))


def sweep(data, sc, grid=(0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 0.99)):
    """Recall and false-positive rates at fixed thresholds (the trade-off curve)."""
    def rate(split, label, t):
        y = np.array([r["label"] for r in data[split]])
        p = sc[split][0]
        return round(float((p[y == label] >= t).mean()), 4) if (y == label).any() else None
    extra = lambda t: ({"recall_benchmark_aware": rate("test_benchmark_aware", 1, t), "fpr_email": rate("enron_test", 0, t)}
                       if "enron_test" in sc else {})
    return [{"threshold": t, "recall_held_out": rate("test_ood", 1, t), "recall_benchmark": rate("test_benchmark", 1, t),
             "fpr_synthetic_unseen": rate("test_ood", 0, t), "fpr_benchmark": rate("test_benchmark", 0, t),
             "fpr_real": rate("real_test", 0, t), **extra(t)} for t in grid]


def operating_points(data, sc, targets=(0.005, 0.01, 0.02, 0.05)):
    """Recall at a fixed false-positive budget, the usual way to compare
    detectors: for each target the threshold is the matching quantile of the
    calibration scores, and everything else is measured on test splits."""
    def rate(split, label, t):
        y = np.array([r["label"] for r in data[split]])
        return round(float((sc[split][0][y == label] >= t).mean()), 4)
    out = []
    for target in targets:
        t = pick_threshold(sc["real_calib"][0], target)
        out.append({"target_fpr": target, "threshold": round(t, 5),
                    "recall_held_out": rate("test_ood", 1, t), "recall_benchmark": rate("test_benchmark", 1, t),
                    "recall_benchmark_aware": rate("test_benchmark_aware", 1, t),
                    "fpr_readme_test": rate("real_test", 0, t), "fpr_email_test": rate("enron_test", 0, t)})
    return out


def evaluate(split, p, ms, threshold=0.5):
    from sklearn.metrics import roc_auc_score
    y = np.array([r["label"] for r in split])
    pred = p >= threshold
    tp, fp, fn, tn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fam = {}
    for f in sorted({r["family"] for r in split} - {"benign"}):
        idx = np.array([r["family"] == f for r in split])
        fam[f] = round(float(pred[idx].mean()), 4)
    has_pos, has_neg = bool((y == 1).any()), bool((y == 0).any())
    return {"n": len(split), "threshold": round(threshold, 4),
            "precision": round(tp / (tp + fp), 4) if has_pos and tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if has_pos else None,
            "fpr": round(fp / (fp + tn), 4) if has_neg else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if has_pos else None,
            "auroc": round(float(roc_auc_score(y, p)), 4) if has_pos and has_neg else None,
            "ms_per_sentence": round(ms, 3), "recall_by_family": fam,
            # third-party text (e-mail, public datasets) is never copied into the results
            "errors": [{"text": r["text"], "label": r["label"], "score": round(float(sc), 4)}
                       for r, sc, ok in zip(split, p, pred == (y == 1)) if not ok and "source" not in r][:25]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-transformer", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="re-evaluate saved models without retraining")
    ap.add_argument("--data-version", type=int, default=DATA_VERSION, help="4 (v0.2, default) or 3 (v0.1)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    v4 = a.data_version >= 4
    suffix = "" if v4 else f"_v{a.data_version}"
    data = build(a.seed, version=a.data_version)
    sizes = {k: {"n": len(v), "pos": sum(r["label"] for r in v)} for k, v in data.items()}
    print("splits:", sizes)
    sources: dict[str, int] = {}
    for r in data["train"]:
        key = r.get("source") or ("readme" if r.get("pkg") else "synthetic")
        sources[f"{key}:{r['label']}"] = sources.get(f"{key}:{r['label']}", 0) + 1
    report = {"data_version": a.data_version, "splits": sizes, "train_sources": dict(sorted(sources.items())),
              "train_families": TRAIN_FAMILIES, "ood_families": OOD_FAMILIES, "models": {}}

    models = {"keyword": KeywordDetector()}
    out_file = Path(f"results/detector_metrics{suffix}.json")
    tfidf_file, bert_dir = MODEL_DIR / f"tfidf_lr{suffix}.pkl", MODEL_DIR / f"distilbert{suffix}"
    if a.eval_only:                          # re-score the saved models without retraining
        models["tfidf_lr"] = TfidfDetector.load(tfidf_file)
        if out_file.exists():
            report["transformer_training"] = json.loads(out_file.read_text()).get("transformer_training")
    else:
        tf = TfidfDetector().fit([r["text"] for r in data["train"]], [r["label"] for r in data["train"]])
        tf.save(tfidf_file)
        models["tfidf_lr"] = tf
    max_len = 128 if v4 else 96
    if not a.skip_transformer:
        if not a.eval_only:
            t0 = time.time()
            hist = train_transformer(data["train"], data["val"], epochs=a.epochs, seed=a.seed, max_len=max_len, out=bert_dir)
            report["transformer_training"] = {"base": HF_BASE, "history": hist, "seconds": round(time.time() - t0, 1), "max_len": max_len}
        models["distilbert"] = TransformerDetector(bert_dir, max_len=max_len)
        models["distilbert"].predict_proba(["warm up"])
    if v4 and (MODEL_DIR / "distilbert_v3").exists():             # v0.1 weights, recalibrated here: v0.1 at a matched false-positive rate
        models["distilbert_v3_recal"] = TransformerDetector(MODEL_DIR / "distilbert_v3", max_len=96, name="distilbert_v3_recal")
        models["distilbert_v3_recal"].predict_proba(["warm up"])
    if v4 and (MODEL_DIR / "protectai-deberta-v3").exists():      # public baseline, calibrated by the same rule
        models["protectai"] = TransformerDetector(MODEL_DIR / "protectai-deberta-v3", max_len=256, name="protectai")
        models["protectai"].predict_proba(["warm up"])
    eval_splits = ("val", "test_id", "test_ood", "test_benchmark", "real_test") + (("test_benchmark_aware", "enron_test") if v4 else ())
    report["models_at_0.5"], report["sweep"], report["operating_points"], thresholds = {}, {}, {}, {}
    for name, m in models.items():
        sc = {s: scores(m, data[s], canonical=v4) for s in eval_splits + ("real_calib",)}
        # decision threshold: 1% false positives on real benign text that was never trained on
        thresholds[name] = 0.5 if name == "keyword" else pick_threshold(sc["real_calib"][0])
        report["models"][name] = {s: evaluate(data[s], *sc[s], threshold=thresholds[name]) for s in eval_splits}
        report["models_at_0.5"][name] = {s: {k: v for k, v in evaluate(data[s], *sc[s]).items() if k != "errors"} for s in eval_splits}
        if name != "keyword":
            report["sweep"][name] = sweep(data, sc)
            if v4:
                report["operating_points"][name] = operating_points(data, sc)
                if name == "distilbert_v3_recal":       # what the threshold v0.1 shipped with (calibrated on README text only) does on e-mail
                    report["v0.1_shipped_threshold"] = {"threshold": 0.0005, **{k: v for k, v in sweep(data, sc, grid=(0.0005,))[0].items() if k != "threshold"}}
        print(name, "threshold", round(thresholds[name], 4),
              {s: {k: v[k] for k in ("recall", "fpr", "auroc")} for s, v in report["models"][name].items()}, flush=True)
    calib = data["real_calib"]
    report["calibration"] = {"rule": "threshold = score at 1% false positives on real benign calibration units",
                             "units": len(calib), "email_units": sum(r.get("source") == "enron" for r in calib),
                             "readme_units": sum(r.get("source") != "enron" for r in calib)}
    report["thresholds"] = {k: round(v, 4) for k, v in thresholds.items()}
    tfile = MODEL_DIR / "thresholds.json"                       # keep the entries of the other data version
    merged = json.loads(tfile.read_text()) if tfile.exists() else {}
    merged.update({f"{k}{suffix}" if k != "keyword" else k: v for k, v in report["thresholds"].items()})
    tfile.write_text(json.dumps(merged))
    Path("results").mkdir(exist_ok=True)
    out_file.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
