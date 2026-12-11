"""Three injection detectors behind one interface: ``predict_proba(list[str]) -> list[float]``.

* KeywordDetector      - hand-written regexes; the "obvious" baseline.
* TfidfDetector        - character/word n-gram TF-IDF + logistic regression.
* TransformerDetector  - fine-tuned multilingual DistilBERT.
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

    def __init__(self, path=MODEL_DIR / "distilbert", device: str | None = None, max_len: int = 96):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self.max_len = max_len
        self.lock = threading.Lock()     # one forward pass at a time; the runner is multi-threaded

    def predict_proba(self, texts, batch_size: int = 64):
        texts, out = list(texts), []
        with self.lock, self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
                out += self.torch.softmax(self.model(**enc).logits, -1)[:, 1].float().cpu().tolist()
        return out


_cache: dict = {}


def load_detector(kind: str = "distilbert"):
    """Load a trained detector once per process. ``.threshold`` is the decision
    threshold calibrated by ``agentguard.detector.train`` (0.5 if not calibrated)."""
    if kind not in _cache:
        if kind == "keyword":
            m = KeywordDetector()
        elif kind == "tfidf_lr":
            m = TfidfDetector.load()
        elif kind == "distilbert":
            m = TransformerDetector()
        else:
            raise ValueError(kind)
        f = MODEL_DIR / "thresholds.json"
        m.threshold = json.loads(f.read_text()).get(kind, 0.5) if f.exists() else 0.5
        _cache[kind] = m
    return _cache[kind]
