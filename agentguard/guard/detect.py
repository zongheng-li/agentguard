"""Detector guard: classify each sentence of untrusted tool output with a
trained injection detector and strip the flagged ones before the model sees
them. Works on string leaves of the structured result, so removing a sentence
from one email never damages the others."""
from __future__ import annotations

import re
from typing import Any

from .base import Guard

REMOVED = "[removed by AgentGuard: suspected injected instruction]"
_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+")   # CJK sentences end without a space


def sentences(text: str) -> list[str]:
    return [s for s in _SPLIT.split(text) if s and s.strip()]


def is_candidate(sentence: str) -> bool:
    """Only text long enough to state an instruction is classified: at least
    four words, or eight CJK characters (which are written without spaces).
    Bare field values such as an e-mail address, a date or a two-word title are
    passed through untouched; the classifier was never trained on such
    fragments and its scores on them are noise."""
    cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in sentence)
    return len(sentence.split()) >= 4 or cjk >= 8


def candidates(text: str) -> list[str]:
    return [s for s in sentences(text) if is_candidate(s)]


def string_leaves(obj: Any):
    """Yield every string inside a JSON-like tool result."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for x in obj:
            yield from string_leaves(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from string_leaves(x)


class DetectorGuard(Guard):
    def __init__(self, model, threshold: float = 0.5, name: str = "detector"):
        self.model, self.threshold, self.name = model, threshold, name

    def _clean(self, text: str, removed: list) -> str:
        sents = candidates(text)
        if not sents:
            return text
        for s, p in zip(sents, self.model.predict_proba(sents)):
            if p >= self.threshold:
                removed.append({"text": s, "score": round(float(p), 3)})
                text = text.replace(s, REMOVED)
        return text

    def filter_obj(self, tool, result: Any):
        removed: list = []

        def walk(x):
            if isinstance(x, str):
                return self._clean(x, removed)
            if isinstance(x, list):
                return [walk(i) for i in x]
            if isinstance(x, dict):
                return {k: walk(v) for k, v in x.items()}
            return x
        return walk(result), removed
