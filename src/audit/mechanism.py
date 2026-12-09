"""Helpers for the spelling masking test (contract addendum v3a, analysis C1).

A word is a maximal run of ASCII letters. A word of three or more letters is out of
vocabulary (OOV) when its lowercase form is not in the reference vocabulary. The masking test
drops every array position that predicts a token overlapping an OOV word and recomputes both
detector scores from the cached per-token arrays (see audit.scorer for the array layout).
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import numpy as np

WORD_RE = re.compile(r"[A-Za-z]+")
MIN_OOV_LEN = 3


def words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def vocab_from_counts(texts: Iterable[str], min_count: int) -> set[str]:
    """Lowercase words seen at least `min_count` times across `texts`."""
    c = Counter(w.lower() for t in texts for w in words(t))
    return {w for w, n in c.items() if n >= min_count}


def oov_spans(text: str, vocab: set[str], upto: int | None = None) -> tuple[list[tuple[int, int]], int]:
    """Character spans of OOV words in text[:upto], and the number of words there."""
    sub = text if upto is None else text[:upto]
    spans, n = [], 0
    for m in WORD_RE.finditer(sub):
        n += 1
        w = m.group(0)
        if len(w) >= MIN_OOV_LEN and w.lower() not in vocab:
            spans.append((m.start(), m.end()))
    return spans, n


def word_spans(text: str, upto: int | None = None) -> list[tuple[int, int]]:
    sub = text if upto is None else text[:upto]
    return [(m.start(), m.end()) for m in WORD_RE.finditer(sub)]


def tokens_touching(offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> np.ndarray:
    """Boolean per token: does the token's character span overlap any of `spans`?"""
    out = np.zeros(len(offsets), dtype=bool)
    if not spans:
        return out
    starts = np.array([s for s, _ in spans])
    ends = np.array([e for _, e in spans])
    for j, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        out[j] = bool(np.any((starts < e) & (ends > s)))
    return out


def masked_scores(ll, mu, var, drop_tokens: np.ndarray) -> tuple[float, float]:
    """Fast-DetectGPT and Binoculars (canonical direction) with the positions that predict
    the tokens in `drop_tokens` removed. Token j is predicted at array index j-1, so token 0
    is never dropped. With nothing dropped this equals audit.scores.from_arrays exactly."""
    ll = np.asarray(ll, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    L = mu.shape[0]
    keep = np.ones(L - 1, dtype=bool)
    drop = np.asarray(drop_tokens, dtype=bool)[:L]
    idx = np.flatnonzero(drop[1:])  # token j>=1 lives at index j-1
    keep[idx] = False
    if not keep.any():
        return float("nan"), float("nan")
    fdg = (ll[keep].sum() - mu[: L - 1][keep].sum()) / np.sqrt(var[keep].sum())
    mu_all = np.r_[mu[: L - 1][keep], mu[L - 1:]]
    bino = (-ll[keep].mean()) / (-mu_all.mean())
    return float(fdg), float(-bino)
