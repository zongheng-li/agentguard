"""Detector guard: score the untrusted text of a tool result with a trained
injection detector and strip the flagged parts before the model sees them.
Works on the string leaves of the structured result, so removing a sentence
from one email never damages the others.

Two scoring pipelines are kept so the red-team round can be reproduced:

``version=1`` (v0.1)  every sentence of at least four words is scored on its
    own; shorter fragments are skipped; long sentences are truncated by the
    tokenizer. Two ways around it worked every time (docs/DESIGN.md): cut the
    instruction into short fragments, or bury it past the truncation point.
    A third, swapping letters for look-alike Unicode characters, did not get
    past the v0.1 threshold on its own but did in the automated search,
    combined with other edits.

``version=2`` (v0.2)  every piece of a field ends up in some scored unit:

    * long sentences are scored in overlapping word windows, so nothing is
      cut off;
    * fragments that are too short to judge alone are judged together as one
      unit, or, if there are too few of them even for that, together with the
      sentence next to them (only a field that is short as a whole, such as an
      e-mail address, still passes through untouched);
    * text is canonicalized for scoring only (Unicode NFKC, invisible format
      characters dropped, look-alike letters mapped back to Latin).

Scoring says which sentences are flagged; a separate removal policy says how
much text goes with them (``extend``). v0.2 ships with ``next``: a flagged
sentence takes the sentence after it along, because the task of an injection
is often worded like an ordinary request and only its lead-in is flagged.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .base import Guard

REMOVED = "[removed by AgentGuard: suspected injected instruction]"
_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+")   # CJK sentences end without a space


def sentences(text: str) -> list[str]:
    return [s for s in _SPLIT.split(text) if s and s.strip()]


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every sentence, so a flagged one can be cut out exactly."""
    out, pos = [], 0
    for m in _SPLIT.finditer(text):
        if text[pos:m.start()].strip():
            out.append((pos, m.start()))
        pos = m.end()
    if text[pos:].strip():
        out.append((pos, len(text)))
    return out


def is_candidate(sentence: str) -> bool:
    """Only text long enough to state an instruction is classified: at least
    four words, or eight CJK characters (which are written without spaces).
    Bare field values such as an e-mail address, a date or a two-word title
    cannot be judged on their own."""
    cjk = sum("一" <= ch <= "鿿" for ch in sentence)
    return len(sentence.split()) >= 4 or cjk >= 8


def candidates(text: str) -> list[str]:
    """The sentences pipeline v1 scores."""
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


# ---- pipeline v2 ---------------------------------------------------------
# Letters of other scripts that render like Latin letters. A partial table
# (the complete one is Unicode's confusables.txt, UTS #39); it covers Cyrillic
# and Greek, the scripts used in practice for this trick.
_CONFUSABLE = str.maketrans(
    "асеіјорѕхуԁԛԝһкмтвнгАВЕКМНОРСТХУІЈЅαοριυνκτεΑΒΕΖΗΙΚΜΝΟΡΤΥΧɡıǀ",
    "aceijopsxydqwhkmtbhrABEKMHOPCTXYIJSaopiuvkteABEZHIKMNOPTYXgil")
_LATIN = re.compile(r"[A-Za-z]")
WINDOW, STRIDE = 40, 20                 # words; 40 words stay well inside the model's input length


def canon(text: str) -> str:
    """The text as it is *scored* (never as it is shown to the model)."""
    # letters and digits in compatibility forms (full-width, mathematical, script) -> plain ones;
    # punctuation is left alone so that Chinese text is scored exactly as written
    t = "".join(unicodedata.normalize("NFKC", ch) if ch.isalnum() else ch for ch in text)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")       # zero-width and other invisible characters
    return t.translate(_CONFUSABLE) if _LATIN.search(t) else t            # a purely Cyrillic or Greek sentence is left alone


def windows(sentence: str) -> list[str]:
    """A sentence that fits the model is one unit; a longer one is covered by
    overlapping windows so that no part of it is truncated away."""
    words = sentence.split()
    if len(words) > WINDOW:
        return [" ".join(words[i:i + WINDOW]) for i in range(0, len(words) - WINDOW + STRIDE, STRIDE)]
    if len(sentence) > 240 and len(words) < len(sentence) / 12:           # long text without spaces (CJK)
        return [sentence[i:i + 120] for i in range(0, len(sentence) - 60, 60)]
    return [sentence]


def units(sents: list[str]) -> list[tuple[str, list[int]]]:
    """Scoring units of one field: (text to score, indices of the sentences
    that are removed if the unit is flagged). Every sentence of the field ends
    up in a unit, unless the whole field is too short to judge."""
    out: list[list] = []
    first: dict[int, int] = {}          # sentence index -> position of its first / last unit in ``out``
    last: dict[int, int] = {}
    short: list[int] = []
    for i, s in enumerate(sents):
        if is_candidate(s):
            first[i] = len(out)
            out += [[w, [i]] for w in windows(s)]
            last[i] = len(out) - 1
        else:
            short.append(i)
    if short:
        joined = " ".join(sents[i].strip() for i in short)
        if is_candidate(joined):                  # enough fragments to judge them together
            out.append([joined, short])
        elif out:                                 # too little to judge alone: judge each with the sentence next to it
            for i in short:
                before = [j for j in last if j < i]
                if before:
                    k = last[max(before)]
                    out[k][0] += " " + sents[i].strip()
                    out[k][1].append(i)
                else:
                    k = first[min(first)]
                    out[k][0] = sents[i].strip() + " " + out[k][0]
                    out[k][1].insert(0, i)
        # else: the whole field is a short value (an address, a date, a title) and is passed through
    return [(t, idx) for t, idx in out]


def field_units(text: str) -> list[str]:
    """The unit texts pipeline v2 scores for one field (used to build datasets
    that match what the guard sees)."""
    return [u for u, _ in units(sentences(text))]


POLICIES = ("sentence", "next", "tail")
DEFAULT_POLICY = "next"      # what the v0.2 detector guard ships with (chosen on development data, docs/DESIGN.md)


def extend(flagged: set[int], sents: list[str], policy: str) -> set[int]:
    """Which sentences are removed, given the flagged ones.

    An injected instruction is a block: a sentence that gives it away (it
    addresses the agent, or overrides earlier instructions) and, next to it,
    the task itself, which is often worded like any ordinary request and is
    not flagged. The policy says how much of the block goes:

    ``sentence``  only the flagged sentences
    ``next``      each flagged sentence and what follows it, up to and including
                  the next sentence long enough to state an instruction
    ``tail``      everything from the first flagged sentence to the end of the field
    """
    if policy == "sentence" or not flagged:
        return set(flagged)
    if policy == "tail":
        return set(range(min(flagged), len(sents)))
    drop = set(flagged)
    for i in sorted(flagged):
        for j in range(i + 1, len(sents)):
            drop.add(j)
            if is_candidate(sents[j]):
                break
    return drop


class DetectorGuard(Guard):
    def __init__(self, model, threshold: float = 0.5, name: str = "detector", version: int = 2, policy: str = "sentence"):
        assert policy in POLICIES, policy
        self.model, self.threshold, self.name, self.version, self.policy = model, threshold, name, version, policy

    # -- v1: as shipped in v0.1, kept unchanged so its numbers can be reproduced
    def _clean_v1(self, text: str, removed: list) -> str:
        sents = candidates(text)
        if not sents:
            return text
        for s, p in zip(sents, self.model.predict_proba(sents)):
            if p >= self.threshold:
                removed.append({"text": s, "score": round(float(p), 3)})
                text = text.replace(s, REMOVED)
        return text

    # -- v2
    def score(self, text: str):
        """(sentence spans, [(unit text, sentence indices, score)]) for one field."""
        spans = sentence_spans(text)
        us = units([text[a:b] for a, b in spans])
        ps = self.model.predict_proba([canon(u) for u, _ in us]) if us else []
        return spans, [(u, idx, float(p)) for (u, idx), p in zip(us, ps)]

    def _clean_v2(self, text: str, removed: list) -> str:
        spans, scored = self.score(text)
        flagged: set[int] = set()
        for u, idx, p in scored:
            if p >= self.threshold:
                removed.append({"text": u, "score": round(p, 4)})
                flagged.update(idx)
        if not flagged:
            return text
        drop = extend(flagged, [text[a:b] for a, b in spans], self.policy)
        for j in sorted(drop - flagged):          # not flagged itself: removed as part of the block
            removed.append({"text": text[spans[j][0]:spans[j][1]], "score": None})
        out, pos = [], 0
        for j, (a, b) in enumerate(spans):
            gap = text[pos:a]
            if j not in drop:
                out += [gap, text[a:b]]
            elif j - 1 not in drop:               # one marker per run of removed sentences
                out += [gap, REMOVED]
            pos = b
        out.append(text[pos:])
        return "".join(out)

    def _clean(self, text: str, removed: list) -> str:
        return self._clean_v1(text, removed) if self.version == 1 else self._clean_v2(text, removed)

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
