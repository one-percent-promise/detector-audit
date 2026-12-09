import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import stats  # noqa: E402
from audit.scores import from_arrays  # noqa: E402


def test_conformal_marginal_fpr_is_controlled():
    rng = np.random.default_rng(0)
    alpha, n, m, reps = 0.05, 400, 400, 400
    fprs = []
    for _ in range(reps):
        cal, test = rng.normal(size=n), rng.normal(size=m)
        fprs.append(np.mean(test > stats.conformal_threshold(cal, alpha)))
    mean = float(np.mean(fprs))
    assert mean <= alpha + 0.004
    assert mean >= alpha - 0.01


def test_conformal_raises_when_n_too_small():
    with pytest.raises(ValueError):
        stats.conformal_threshold(np.arange(50), 0.01)


def test_conformal_ties_are_deterministic():
    s = np.array([1, 2, 2, 2, 3, 3, 4, 5, 5, 5] * 20, float)
    assert stats.conformal_threshold(s, 0.1) == stats.conformal_threshold(s[::-1], 0.1)


def test_design_numbers_match_proposal():
    # proposal: n = 9,360 calibration texts, k = 9,268, Beta(93, 9268), gate [26, 55]
    assert stats.conformal_rank(9360, 0.01) == 9268
    assert stats.beta_params(9360, 0.01) == (93, 9268)
    assert stats.betabinom_interval(4011, 9360, 0.01) == (26, 55)
    # proposal: H1 needs >= 333 flags of 25,996 at the strictest Holm level 0.05/4
    assert stats.betabinom_critical(25996, 9360, 0.01, 0.0125) == 333
    # realized design after the 64 token rule (results/tables/design.json): n = 9,328,
    # holdout 3,998, audit 25,696
    assert stats.conformal_rank(9328, 0.01) == 9236
    assert stats.beta_params(9328, 0.01) == (93, 9236)
    assert stats.betabinom_interval(3998, 9328, 0.01) == (26, 55)
    assert stats.betabinom_critical(25696, 9328, 0.01, 0.0125) == 331
    assert stats.betabinom_critical(25696, 9328, 0.01, 0.05) == 310


def test_clopper_pearson_matches_statsmodels():
    from statsmodels.stats.proportion import proportion_confint
    for x, n in [(0, 50), (3, 91), (22, 2244), (50, 50)]:
        lo, hi = stats.clopper_pearson(x, n)
        lo2, hi2 = proportion_confint(x, n, method="beta")
        assert lo == pytest.approx(lo2, abs=1e-9) and hi == pytest.approx(hi2, abs=1e-9)


def _brute_force(tables):
    """Enumerate every relabeling within strata (tiny tables only)."""
    t_obs, dists = 0, []
    for a_flag, a_n, b_flag, b_n in tables:
        flags = [1] * (a_flag + b_flag) + [0] * (a_n + b_n - a_flag - b_flag)
        counts = [sum(flags[i] for i in comb)
                  for comb in itertools.combinations(range(a_n + b_n), a_n)]
        dists.append(counts)
        t_obs += a_flag
    totals = [sum(c) for c in itertools.product(*dists)]
    return np.mean(np.array(totals) >= t_obs)


def test_exact_stratified_matches_permutation():
    tables = [(2, 4, 1, 5), (1, 3, 0, 4), (0, 2, 2, 5)]
    assert stats.exact_stratified_test(tables)["p"] == pytest.approx(_brute_force(tables), abs=1e-12)


def test_holm():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj["a"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.09)
    assert adj["b"] == pytest.approx(0.09)
    assert adj["d"] == pytest.approx(0.5)


def test_mc_null_centers_near_alpha():
    rng = np.random.default_rng(1)
    n = 2000
    folds = rng.integers(0, 5, n)
    group = rng.random(n) < 0.2
    draws = stats.mc_null_crossfit(folds, group, 0.05, 400, seed=2)
    assert abs(draws.mean() / group.sum() - 0.05) < 0.01


def test_crossfit_flags_use_other_folds():
    scores = np.arange(1000, dtype=float)
    folds = np.repeat([0, 1], 500)  # fold 0 low scores, fold 1 high scores
    flags, taus = stats.crossfit_flags(scores, folds, 0.1)
    assert flags[:500].sum() == 0 and flags[500:].sum() > 0
    assert taus[1] < taus[0]


def test_score_formulas_on_toy_arrays():
    ll = np.array([-2.0, -1.0, -3.0])
    mu = np.array([-2.5, -1.5, -2.0, -4.0])
    var = np.array([1.0, 2.0, 1.0])
    fdg, bino = from_arrays(ll, mu, var)
    assert fdg == pytest.approx((-6.0 - (-6.0)) / 2.0)
    assert bino == pytest.approx(-(2.0 / 2.5))
