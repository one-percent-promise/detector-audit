import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import mechanism as mech  # noqa: E402
from audit.scores import from_arrays  # noqa: E402


def _arrays(L, seed=0):
    rng = np.random.default_rng(seed)
    ll = -rng.gamma(2.0, 1.5, size=L - 1)
    mu = -rng.gamma(2.0, 1.2, size=L)
    var = rng.gamma(2.0, 1.0, size=L - 1)
    return ll, mu, var


def test_empty_mask_reproduces_cached_scores():
    for L in [2, 5, 64, 512]:
        ll, mu, var = _arrays(L, seed=L)
        got = mech.masked_scores(ll, mu, var, np.zeros(L, bool))
        want = from_arrays(ll, mu, var)
        assert abs(got[0] - want[0]) < 1e-12 and abs(got[1] - want[1]) < 1e-12


def test_dropping_token_j_removes_index_j_minus_1():
    L = 10
    ll, mu, var = _arrays(L, seed=1)
    drop = np.zeros(L, bool)
    drop[[0, 4, 9]] = True  # token 0 has no prediction and is ignored
    keep = np.ones(L - 1, bool)
    keep[[3, 8]] = False
    fdg = (ll[keep].sum() - mu[: L - 1][keep].sum()) / np.sqrt(var[keep].sum())
    bino = -((-ll[keep].mean()) / (-np.r_[mu[: L - 1][keep], mu[L - 1]].mean()))
    got = mech.masked_scores(ll, mu, var, drop)
    assert abs(got[0] - fdg) < 1e-12 and abs(got[1] - bino) < 1e-12


def test_oov_spans_and_token_overlap():
    vocab = {"the", "cat", "sat", "on", "mat"}
    text = "The catt sat on teh mat, ok?"
    spans, n = mech.oov_spans(text, vocab)
    assert n == 7
    assert [text[s:e] for s, e in spans] == ["catt", "teh"]  # "ok" is too short to count
    offsets = [(0, 3), (3, 8), (8, 12), (12, 15), (15, 19), (19, 23), (23, 24)]
    touch = mech.tokens_touching(offsets, spans)
    assert touch.tolist() == [False, True, False, False, True, False, False]


def test_vocab_from_counts():
    v = mech.vocab_from_counts(["a Bb bb", "bb cc", "CC dd"], min_count=2)
    assert v == {"bb", "cc"}
