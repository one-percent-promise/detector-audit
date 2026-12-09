"""Detector scores from the cached per-token arrays (see audit.scorer).

Canonical convention: higher = more likely AI, for both detectors.

Fast-DetectGPT, analytic criterion (official `get_sampling_discrepancy_analytic`):
    (sum_t ll[t] - sum_t mu[t]) / sqrt(sum_t var[t]),  t = 0..L-2
Binoculars (official `compute_score`: perplexity / entropy in binoculars/metrics.py):
    log-ppl  = mean_{t=0..L-2} -ll[t]          (performer = instruct logits, shifted)
    x-ppl    = mean_{t=0..L-1} -mu[t]          (observer probs vs performer log-probs, all L positions)
    B = log-ppl / x-ppl, lower = more AI, so the canonical score is -B.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def from_arrays(ll: np.ndarray, mu: np.ndarray, var: np.ndarray) -> tuple[float, float]:
    ll = np.asarray(ll, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    L = mu.shape[0]
    fdg = (ll.sum() - mu[: L - 1].sum()) / np.sqrt(var.sum())
    bino = (-ll.mean()) / (-mu.mean())
    return float(fdg), float(-bino)


def summarize(rec: dict) -> dict:
    """Per-text sums kept next to the arrays in the cache."""
    ll, mu, var = rec["ll"], rec["mu"], rec["var"]
    fdg, bino = from_arrays(ll, mu, var)
    finite = bool(np.isfinite(ll).all() and np.isfinite(mu).all() and np.isfinite(var).all()
                  and np.isfinite(fdg) and np.isfinite(bino))
    return {"fastdetectgpt": fdg, "binoculars": bino, "finite": finite}


def load_scores(score_dir: Path, dataset: str, truncate: int | None = None) -> pd.DataFrame:
    """Read all part files for a dataset and return one row per text_id with both scores.
    `truncate` recomputes the scores on the first `truncate` tokens (sensitivity only)."""
    parts = sorted((score_dir / dataset).glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=["text_id", "fastdetectgpt", "binoculars"])
    df = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    df = df.drop_duplicates("text_id", keep="last")
    if truncate is not None:
        rows = []
        for ll, mu, var in zip(df["ll"], df["mu"], df["var"]):
            L = min(len(mu), truncate)
            rows.append(from_arrays(ll[: L - 1], mu[:L], var[: L - 1]))
        df["fastdetectgpt"], df["binoculars"] = zip(*rows)
    return df.drop(columns=["ll", "mu", "var"])
