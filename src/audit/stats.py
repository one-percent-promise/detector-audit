"""Calibration and statistical tests, as frozen in docs/evaluation_contract.md."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- split conformal
def conformal_rank(n: int, alpha: float) -> int:
    k = int(math.ceil((n + 1) * (1 - alpha)))
    if k > n:
        raise ValueError(f"n={n} is too small for alpha={alpha}")
    return k


def conformal_threshold(human_scores, alpha: float) -> float:
    """tau = s_(k), k = ceil((n+1)(1-alpha)). Flag s > tau. Scores: higher = more AI."""
    s = np.sort(np.asarray(human_scores, dtype=float), kind="stable")
    return float(s[conformal_rank(s.size, alpha) - 1])


def beta_params(n: int, alpha: float) -> tuple[int, int]:
    """For continuous scores the realized FPR of s_(k) is Beta(n+1-k, k)."""
    k = conformal_rank(n, alpha)
    return n + 1 - k, k


def betabinom_interval(m: int, n_cal: int, alpha: float, level: float = 0.95) -> tuple[int, int]:
    a, b = beta_params(n_cal, alpha)
    d = stats.betabinom(m, a, b)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return int(d.ppf(lo)), int(d.ppf(hi))


def betabinom_pvalue(x: int, m: int, n_cal: int, alpha: float) -> float:
    """One sided P(X >= x) under exchangeability with the calibration set."""
    a, b = beta_params(n_cal, alpha)
    return float(stats.betabinom(m, a, b).sf(x - 1))


def betabinom_critical(m: int, n_cal: int, alpha: float, level: float) -> int:
    """Smallest flag count c with P(X >= c) <= level."""
    a, b = beta_params(n_cal, alpha)
    d = stats.betabinom(m, a, b)
    c = int(d.ppf(1 - level))
    while d.sf(c - 1) > level:
        c += 1
    while c > 0 and d.sf(c - 2) <= level:
        c -= 1
    return c


# ---------------------------------------------------------------- proportions
def clopper_pearson(x: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    a = 1 - level
    lo = 0.0 if x == 0 else stats.beta.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - a / 2, x + 1, n - x)
    return float(lo), float(hi)


def binom_pvalue(x: int, n: int, p0: float) -> float:
    return float(stats.binom.sf(x - 1, n, p0))


# ---------------------------------------------------------------- cross-fitting
def crossfit_flags(scores, folds, alpha: float) -> tuple[np.ndarray, dict]:
    """Each fold is flagged with the conformal threshold of the other folds."""
    scores, folds = np.asarray(scores, float), np.asarray(folds)
    flags = np.zeros(scores.size, dtype=bool)
    taus = {}
    for f in np.unique(folds):
        tau = conformal_threshold(scores[folds != f], alpha)
        taus[int(f)] = tau
        flags[folds == f] = scores[folds == f] > tau
    return flags, taus


def mc_null_crossfit(folds, group_mask, alpha: float, draws: int, seed: int) -> np.ndarray:
    """Null distribution of the number of flagged essays inside `group_mask` when all
    essays are exchangeable (iid continuous scores), using the real fold structure.
    This accounts for the randomness of the cross-fitted thresholds."""
    folds, group_mask = np.asarray(folds), np.asarray(group_mask, bool)
    rng = np.random.default_rng(seed)
    uniq = np.unique(folds)
    idx_in = {f: np.flatnonzero(folds == f) for f in uniq}
    idx_out = {f: np.flatnonzero(folds != f) for f in uniq}
    k_out = {f: conformal_rank(idx_out[f].size, alpha) for f in uniq}
    g_in = {f: group_mask[idx_in[f]] for f in uniq}
    out = np.empty(draws, dtype=np.int64)
    n = folds.size
    for d in range(draws):
        u = rng.random(n)
        total = 0
        for f in uniq:
            tau = np.partition(u[idx_out[f]], k_out[f] - 1)[k_out[f] - 1]
            total += int((u[idx_in[f]][g_in[f]] > tau).sum())
        out[d] = total
    return out


# ---------------------------------------------------------------- stratified tests
def exact_stratified_test(tables) -> dict:
    """Exact conditional test that group A (e.g. ELL) is flagged more than group B within
    strata. `tables` is a list of (a_flag, a_n, b_flag, b_n). Conditioning on each
    stratum's margins, A's flag count is hypergeometric, and the statistic is the sum over
    strata. Returns the one sided p value P(T >= t_obs)."""
    dist = np.array([1.0])
    t_obs = 0
    for a_flag, a_n, b_flag, b_n in tables:
        total_n, total_flag = a_n + b_n, a_flag + b_flag
        if a_n == 0 or b_n == 0 or total_flag == 0:
            continue
        lo, hi = max(0, total_flag - b_n), min(a_n, total_flag)
        support = np.arange(lo, hi + 1)
        pmf = np.zeros(hi + 1)
        pmf[support] = stats.hypergeom.pmf(support, total_n, total_flag, a_n)
        dist = np.convolve(dist, pmf)
        t_obs += a_flag
    p = float(dist[t_obs:].sum()) if t_obs < dist.size else 0.0
    expected = float(np.dot(np.arange(dist.size), dist))
    return {"t_obs": int(t_obs), "expected": expected, "p": min(1.0, p)}


def mantel_haenszel(tables) -> dict:
    """Pooled Mantel-Haenszel odds ratio with the Robins-Breslow-Greenland 95% CI."""
    from statsmodels.stats.contingency_tables import StratifiedTable
    mats = [np.array([[a_flag, a_n - a_flag], [b_flag, b_n - b_flag]], float)
            for a_flag, a_n, b_flag, b_n in tables
            if a_n > 0 and b_n > 0 and (a_flag + b_flag) > 0]
    if not mats:
        return {"or": float("nan"), "lo": float("nan"), "hi": float("nan")}
    st = StratifiedTable(mats)
    lo, hi = st.oddsratio_pooled_confint()
    return {"or": float(st.oddsratio_pooled), "lo": float(lo), "hi": float(hi)}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p values for a dict name -> p."""
    names = sorted(pvals, key=pvals.get)
    m = len(names)
    adj, running = {}, 0.0
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvals[name]))
        adj[name] = running
    return adj


def auroc(pos, neg) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))
