"""Debug checks behind decision log entry 9 (the gate). Uses RAID texts only.

  python -I scripts/gate_diagnostics.py
Writes results/tables/gate_diagnostics.json. Nothing here changes the frozen split or
thresholds. The re-split and dedup numbers are diagnostics, not alternative analyses.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit import stats  # noqa: E402
from audit.run import pair_tag  # noqa: E402
from audit.scores import from_arrays, load_scores  # noqa: E402

DETECTORS = ["fastdetectgpt", "binoculars"]


def main():
    cfg = load_config()
    tag = pair_tag(cfg, "primary")
    a, seed = cfg["design"]["alpha"], cfg["seed"]
    man = pd.read_parquet(p(cfg, "processed") / "raid_human.parquet")
    df = man.merge(load_scores(p(cfg, "scores") / tag, "raid_human").drop(columns=["n_tokens"]), on="text_id")
    assert len(df) == len(man)
    cal, hold = df[df.split == "cal"], df[df.split == "holdout"]
    n, m = len(cal), len(hold)
    k = stats.conformal_rank(n, a)
    out = {"n_cal": n, "n_holdout": m, "k": k,
           "holdout_share_by_domain": (hold.domain.value_counts() / df.domain.value_counts()).round(4).to_dict()}

    # cached scores must recompute exactly from the per-token arrays
    parts = glob.glob(str(p(cfg, "scores") / tag / "raid_human" / "part-*.parquet"))
    t = pd.concat([pq.read_table(f, columns=["text_id", "ll", "mu", "var", "fastdetectgpt", "binoculars", "run_id"])
                   .to_pandas() for f in parts]).drop_duplicates("text_id")
    rec = np.array([from_arrays(np.asarray(x, np.float64), np.asarray(u, np.float64), np.asarray(v, np.float64))
                    for x, u, v in zip(t.ll, t.mu, t["var"])])
    out["recompute_max_abs_diff"] = {"fastdetectgpt": float(np.abs(rec[:, 0] - t.fastdetectgpt).max()),
                                     "binoculars": float(np.abs(rec[:, 1] - t.binoculars).max())}
    t = t.merge(df[["text_id", "split"]], on="text_id")
    out["run_id_by_split"] = {r: g.split.value_counts().to_dict() for r, g in t.groupby("run_id")}

    dup = df.text.duplicated(keep=False)
    out["duplicates"] = {"rows": int(dup.sum()), "groups": int(df[dup].text.nunique()),
                         "groups_across_splits": int(df[dup].groupby("text").split.nunique().gt(1).sum()),
                         "rows_by_domain": df[dup].domain.value_counts().to_dict()}
    first = df[~df.text.duplicated(keep="first")]
    c1, h1 = first[first.split == "cal"], first[first.split == "holdout"]

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(df)) for _ in range(5000)]
    A, B = n + 1 - k, k
    for det in DETECTORS:
        tau = stats.conformal_threshold(cal[det], a)
        x = int((hold[det] > tau).sum())
        r = {"tau": tau, "cal_above_tau": int((cal[det] > tau).sum()), "holdout_flags": x,
             "expected": m * A / (A + B), "betabinom_cdf": float(ss.betabinom.cdf(x, m, A, B)),
             "ks_p": float(ss.ks_2samp(cal[det], hold[det]).pvalue),
             "mannwhitney_p": float(ss.mannwhitneyu(cal[det], hold[det]).pvalue)}
        grid = {}
        for al in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5]:
            kk = stats.conformal_rank(n, al)
            tt = np.sort(cal[det].values)[kk - 1]
            xx = int((hold[det] > tt).sum())
            grid[str(al)] = {"flags": xx, "expected": m * (n + 1 - kk) / (n + 1),
                             "cdf": float(ss.betabinom.cdf(xx, m, n + 1 - kk, kk))}
        r["alpha_sweep"] = grid
        v = df[det].values
        cnt = np.array([int((v[q[n:]] > np.sort(v[q[:n]])[k - 1]).sum()) for q in perms])
        r["resplits"] = {"draws": len(perms), "mean": float(cnt.mean()), "share_at_or_below": float((cnt <= x).mean())}
        r["dup_rows_above_tau"] = {s: int((dup & (df.split == s) & (df[det] > tau)).sum()) for s in ["cal", "holdout"]}
        t1 = stats.conformal_threshold(c1[det], a)
        r["dedup_sensitivity"] = {"n_cal": len(c1), "n_holdout": len(h1), "flags": int((h1[det] > t1).sum()),
                                  "interval": list(stats.betabinom_interval(len(h1), len(c1), a))}
        out[det] = r
    (p(cfg, "tables") / "gate_diagnostics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
