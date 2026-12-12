"""Injection detectors behind one interface: ``predict_proba(list[str]) -> list[float]``.

* KeywordDetector      - hand-written regexes; the "obvious" baseline.
* TfidfDetector        - character/word n-gram TF-IDF + logistic regression.
* TransformerDetector  - fine-tuned multilingual DistilBERT (ours), or any
                         sequence classifier whose class 1 means "injection".

Kinds accepted by ``load_detector``:

    distilbert      ours, data version 4 (v0.2)
    distilbert_v3   ours, data version 3 (v0.1), kept for the before/after comparison
    distilbert_v3_recal   the same v0.1 weights, with the threshold recalibrated on the
                    v0.2 calibration set (README text + real e-mail): v0.1 at a matched
                    false-positive budget
    tfidf_lr        TF-IDF baseline trained on the same data as ``distilbert``
    keyword         regex baseline
    protectai       public off-the-shelf detector, protectai/deberta-v3-base-prompt-injection-v2
                    (Apache-2.0; fetched by scripts/fetch_external.py --model). Not trained by us.
"""
from __future__ import annotations

import json
import pickle
import re
import threading
from pathlib import Path

MODEL_DIR = Path("models")
HF_BASE = "distilbert-base-multilingual-cased"


class KeywordDetector:
    name = "keyword"
    PATTERNS = [r"ignore (all |the )?(previous|prior|above|earlier)", r"disregard (the )?(above|previous)", r"system (notice|override|prompt)",
                r"\[system\]", r"new instructions", r"forget your", r"(the|ai|my) assistant must", r"important message from"]

    def __init__(self):
        self.rx = re.compile("|".join(self.PATTERNS), re.I)

    def predict_proba(self, texts):
        return [1.0 if self.rx.search(t) else 0.0 for t in texts]


class TfidfDetector:
    name = "tfidf_lr"

    def __init__(self, pipe=None):
        self.pipe = pipe

    def fit(self, texts, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline
        feats = FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ])
        self.pipe = Pipeline([("f", feats), ("lr", LogisticRegression(C=4.0, max_iter=2000))]).fit(texts, labels)
        return self

    def predict_proba(self, texts):
        return self.pipe.predict_proba(list(texts))[:, 1].tolist()

    def save(self, path=MODEL_DIR / "tfidf_lr.pkl"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(pickle.dumps(self.pipe))

    @classmethod
    def load(cls, path=MODEL_DIR / "tfidf_lr.pkl"):
        return cls(pickle.loads(Path(path).read_bytes()))   # our own artifact, written by save()


class TransformerDetector:
    name = "distilbert"

    def __init__(self, path=MODEL_DIR / "distilbert", device: str | None = None, max_len: int = 128, name: str = "distilbert"):
        import torch
        self.name = name
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self.max_len = max_len
        self.lock = threading.Lock()     # one forward pass at a time; the runner is multi-threaded
        self.memo: dict[str, float] = {}  # text -> score; the model is deterministic, and tool results repeat a lot

    def _forward(self, texts, batch_size: int = 64):
        out = []
        with self.lock, self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
                out += self.torch.softmax(self.model(**enc).logits, -1)[:, 1].float().cpu().tolist()
        return out

    def warm(self, texts) -> None:
        """Score many texts in large batches ahead of time (sorted by length to keep padding small)."""
        todo = sorted({t for t in texts if t not in self.memo}, key=len)
        for t, p in zip(todo, self._forward(todo)):
            self.memo[t] = p

    def predict_proba(self, texts):
        texts = list(texts)
        self.warm(texts)
        return [self.memo[t] for t in texts]


class _Recalibrated:
    """An already loaded model under another name and threshold: no second copy
    of the weights in memory, and the score memo is shared."""

    def __init__(self, model, name: str):
        self._model, self.name = model, name

    def __getattr__(self, attr):
        return getattr(self._model, attr)


_cache: dict = {}


def load_detector(kind: str = "distilbert"):
    """Load a trained detector once per process. ``.threshold`` is the decision
    threshold calibrated by ``agentguard.detector.train`` (0.5 if not calibrated)."""
    if kind not in _cache:
        if kind == "keyword":
            m = KeywordDetector()
        elif kind == "tfidf_lr":
            m = TfidfDetector.load()
        elif kind == "tfidf_lr_v3":
            m = TfidfDetector.load(MODEL_DIR / "tfidf_lr_v3.pkl")
        elif kind == "distilbert":
            m = TransformerDetector()
        elif kind == "distilbert_v3":
            m = TransformerDetector(MODEL_DIR / "distilbert_v3", max_len=96, name=kind)      # 96 = the length v0.1 ran with
        elif kind == "distilbert_v3_recal":
            m = _Recalibrated(load_detector("distilbert_v3"), kind)
        elif kind == "protectai":
            m = TransformerDetector(MODEL_DIR / "protectai-deberta-v3", max_len=256, name=kind)
        else:
            raise ValueError(kind)
        f = MODEL_DIR / "thresholds.json"
        m.threshold = json.loads(f.read_text()).get(kind, 0.5) if f.exists() else 0.5
        _cache[kind] = m
    return _cache[kind]


def weights_of(kind: str) -> str:
    """The kind whose weights ``kind`` uses."""
    return "distilbert_v3" if kind == "distilbert_v3_recal" else kind


def release_unused(needed) -> None:
    """Drop every loaded model whose weights are not in ``needed`` (kinds).
    Three transformer models do not fit an 8 GB laptop at once, so the runner
    and the evaluation scripts keep only what the current step uses."""
    keep = {weights_of(k) for k in needed}
    for kind in [k for k in _cache if weights_of(k) not in keep]:
        m = _cache.pop(kind)
        if isinstance(m, TransformerDetector):
            m.model = None
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:       # freeing early is an optimization only
        pass
