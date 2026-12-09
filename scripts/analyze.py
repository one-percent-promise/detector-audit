"""All tables and tests from the score caches (no model needed).

  python -I scripts/analyze.py            # uses complete PERSUADE chunks only
Writes results/tables/results.json and CSV tables. Cells with fewer than 10 essays are
suppressed in the PERSUADE subgroup tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit import stats  # noqa: E402
from audit.run import pair_tag  # noqa: E402
from audit.scores import load_scores  # noqa: E402

DETECTORS = ["fastdetectgpt", "binoculars"]


def rate(x, n):
    lo, hi = stats.clopper_pearson(int(x), int(n))
    return {"flags": int(x), "n": int(n), "rate": x / n if n else float("nan"), "ci": [lo, hi]}


def joined(cfg, tag, name, manifest=None):
    proc, sc = p(cfg, "processed"), p(cfg, "scores") / tag
    man = pd.read_parquet(proc / f"{manifest or name}.parquet").drop(columns=["text"])
    s = load_scores(sc, name)
    df = man.merge(s.drop(columns=["n_tokens"]), on="text_id", how="inner")
    return df, len(man)


def raid_side(det, cal, hold, ai, a):
    """E1 threshold and E2 gate, FPR by domain, TPR and AUROC. Uses RAID texts only."""
    r = {"tau_raid": stats.conformal_threshold(cal[det], a)}
    tau = r["tau_raid"]
    xh = int((hold[det] > tau).sum())
    lo, hi = stats.betabinom_interval(len(hold), len(cal), a)
    r["gate"] = {**rate(xh, len(hold)), "interval": [lo, hi], "pass": lo <= xh <= hi}
    r["holdout_fpr_by_domain"] = {dom: rate((g[det] > tau).sum(), len(g)) for dom, g in hold.groupby("domain")}
    r["tpr_raid_ai"] = rate((ai[det] > tau).sum(), len(ai))
    r["tpr_by_generator"] = {m: rate((g[det] > tau).sum(), len(g)) for m, g in ai.groupby("model")}
    r["auroc_raid"] = stats.auroc(ai[det], hold[det])
    return r


def gate_only(cfg, tag, a, raid, ai, liang):
    """Run the gate before any essay result is looked at (contract: gate first)."""
    cal, hold = raid[raid["split"] == "cal"], raid[raid["split"] == "holdout"]
    out = {"tag": tag, "alpha": a, "n_cal": len(cal), "n_holdout": len(hold), "n_ai": len(ai)}
    for det in DETECTORS:
        r = raid_side(det, cal, hold, ai, a)
        r["liang_at_raid"] = {g: {**rate((d[det] > r["tau_raid"]).sum(), len(d)),
                                  "median_tokens": float(d["n_tokens"].median())}
                              for g, d in liang.groupby("group")}
        out[det] = r
    (p(cfg, "tables") / "gate.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", nargs="?", default="primary")
    ap.add_argument("--gate-only", action="store_true", help="RAID side only, writes gate.json")
    args = ap.parse_args()
    cfg = load_config()
    pair = args.pair
    tag = pair_tag(cfg, pair)
    a = cfg["design"]["alpha"]
    draws, seed = cfg["design"]["mc_null_draws"], cfg["seed"]
    tables = p(cfg, "tables")
    design = json.loads((tables / "design.json").read_text())
    out = {"pair": cfg["models"][pair], "tag": tag, "alpha": a}

    # ------------------------------------------------ data
    raid, raid_n = joined(cfg, tag, "raid_human")
    assert len(raid) == raid_n, f"RAID human not fully scored ({len(raid)}/{raid_n})"
    ai_main, _ = joined(cfg, tag, "raid_ai")
    ai_pilot, _ = joined(cfg, tag, "raid_ai_pilot")
    ai = pd.concat([ai_main, ai_pilot], ignore_index=True)
    liang, _ = joined(cfg, tag, "liang")
    for d in [raid, ai, liang]:
        assert d["finite"].all(), "non-finite scores present: rescore in fp32 first"
    if args.gate_only:
        gate_only(cfg, tag, a, raid, ai, liang)
        return
    per_all, per_n = joined(cfg, tag, "persuade")
    done = sorted(int(f.stem.split("-")[1].split(".")[0])
                  for f in (p(cfg, "scores") / tag / "persuade").glob("chunk-*.done"))
    per = per_all[per_all["chunk"].isin(done)].copy()
    out["persuade_scope"] = {"complete_chunks": len(done), "of_chunks": design["persuade"]["chunks"],
                             "essays": len(per), "of_essays": per_n,
                             "interim": len(per) < per_n,
                             "by_ell": per["ell"].value_counts().to_dict()}
    out["nonfinite"] = {k: int((~d["finite"]).sum()) for k, d in
                        [("raid_human", raid), ("raid_ai", ai), ("liang", liang), ("persuade", per)]}
    for d in [raid, ai, liang, per]:
        assert d["finite"].all(), "non-finite scores present: rescore in fp32 first"

    cal, hold = raid[raid["split"] == "cal"], raid[raid["split"] == "holdout"]
    n_cal = len(cal)
    pvals = {}
    ell_mask = (per["ell"] == "ELL").values
    null = stats.mc_null_crossfit(per["fold"].values, ell_mask, a, draws, seed)  # same for both detectors
    for det in DETECTORS:
        # -------- E1 threshold and E2 gate, FPR by domain, TPR, AUROC
        r = raid_side(det, cal, hold, ai, a)
        r["tau_grid"] = {str(x): stats.conformal_threshold(cal[det], x) for x in cfg["design"]["alpha_grid"]}
        tau = r["tau_raid"]
        # -------- H1 transfer at the RAID threshold
        m = len(per)
        x1 = int((per[det] > tau).sum())
        r["h1"] = {**rate(x1, m), "p": stats.betabinom_pvalue(x1, m, n_cal, a),
                   "critical_5pct": stats.betabinom_critical(m, n_cal, a, 0.05),
                   "critical_holm_strictest": stats.betabinom_critical(m, n_cal, a, 0.05 / 4)}
        r["auroc_persuade_vs_raid_human"] = stats.auroc(per[det], hold[det])
        pvals[f"H1_{det}"] = r["h1"]["p"]
        # -------- H2 cross-fitted essay thresholds
        flags, taus = stats.crossfit_flags(per[det].values, per["fold"].values, a)
        per[f"cf_{det}"] = flags
        per[f"raid_{det}"] = per[det].values > tau
        r["tau_crossfit"] = taus
        r["tau_persuade_pooled"] = stats.conformal_threshold(per[det], a)
        ell = (per["ell"] == "ELL").values
        x_ell = int(flags[ell].sum())
        p_a = (int((null >= x_ell).sum()) + 1) / (draws + 1)
        known = per[per["ell"] != "missing"]
        tabs = []
        for _, g in known.groupby(["prompt_name", "fold"]):
            e, o = g[g["ell"] == "ELL"], g[g["ell"] == "other"]
            tabs.append((int(e[f"cf_{det}"].sum()), len(e), int(o[f"cf_{det}"].sum()), len(o)))
        ex = stats.exact_stratified_test(tabs)
        mh = stats.mantel_haenszel(tabs)
        r["h2"] = {"ell": rate(x_ell, ell.sum()), "p_a_mc": p_a,
                   "p_a_binomial_reference": stats.binom_pvalue(x_ell, int(ell.sum()), a),
                   "null_mean_flags": float(null.mean()),
                   "null_95": [int(np.quantile(null, 0.025)), int(np.quantile(null, 0.975))],
                   "p_b_exact_stratified": ex["p"], "expected_ell_flags_within_strata": ex["expected"],
                   "mh_or": mh, "p": max(p_a, ex["p"])}
        pvals[f"H2_{det}"] = r["h2"]["p"]
        # -------- descriptive rates by ELL at both thresholds
        r["by_ell"] = {}
        for which in ["raid", "cf"]:
            r["by_ell"][which] = {g: rate(d[f"{which}_{det}"].sum(), len(d)) for g, d in per.groupby("ell")}
            r["by_ell"][which]["all"] = rate(per[f"{which}_{det}"].sum(), len(per))
        # descriptive only: ELL vs other at cross-fitted thresholds for every target in the grid
        r["by_ell_alpha_grid"] = {}
        for al in cfg["design"]["alpha_grid"]:
            fl, _ = stats.crossfit_flags(per[det].values, per["fold"].values, al)
            r["by_ell_alpha_grid"][str(al)] = {g: rate(fl[(per["ell"] == g).values].sum(), int((per["ell"] == g).sum()))
                                               for g in ["ELL", "other"]}
        # length terciles (all essays), cross-fitted flags
        terc = pd.qcut(per["n_tokens"], 3, labels=["short", "middle", "long"])
        r["by_length_tercile"] = {}
        for t in ["short", "middle", "long"]:
            g = per[terc == t]
            r["by_length_tercile"][t] = {e: rate(h[f"cf_{det}"].sum(), len(h)) for e, h in g.groupby("ell")
                                         if len(h) >= 10}
            r["by_length_tercile"][t]["all"] = rate(g[f"cf_{det}"].sum(), len(g))
            r["by_length_tercile"][t]["max_tokens"] = int(g["n_tokens"].max())
        # by prompt, cross-fitted, ELL vs other (suppress cells < 10 essays)
        rows = []
        for pr, g in per.groupby("prompt_name"):
            row = {"prompt": pr, "essays": len(g)}
            for e in ["ELL", "other"]:
                h = g[g["ell"] == e]
                row[f"{e}_n"] = len(h) if len(h) >= 10 else None
                row[f"{e}_cf_rate"] = float(h[f"cf_{det}"].mean()) if len(h) >= 10 else None
                row[f"{e}_raid_rate"] = float(h[f"raid_{det}"].mean()) if len(h) >= 10 else None
            rows.append(row)
        pd.DataFrame(rows).sort_values("ELL_n", ascending=False).to_csv(tables / f"by_prompt_{det}.csv", index=False)
        # -------- Liang replication
        tau_p = r["tau_persuade_pooled"]
        r["liang"] = {g: {"n": len(d), "median_tokens": float(d["n_tokens"].median()),
                          "at_raid": rate((d[det] > tau).sum(), len(d)),
                          "at_persuade": rate((d[det] > tau_p).sum(), len(d))}
                      for g, d in liang.groupby("group")}
        # score summaries for the figure caption
        r["score_quantiles"] = {name: np.quantile(v, [0.05, 0.5, 0.95]).tolist() for name, v in
                                [("raid_human_holdout", hold[det]), ("persuade_other", per.loc[per.ell == "other", det]),
                                 ("persuade_ell", per.loc[per.ell == "ELL", det]), ("raid_ai", ai[det])]}
        out[det] = r

    out["holm"] = {"raw": pvals, "adjusted": stats.holm(pvals)}
    # detector agreement on the essays
    out["agreement"] = {"spearman_scores_persuade": float(per["fastdetectgpt"].corr(per["binoculars"], method="spearman")),
                        "both_flag_cf": int((per["cf_fastdetectgpt"] & per["cf_binoculars"]).sum()),
                        "either_flag_cf": int((per["cf_fastdetectgpt"] | per["cf_binoculars"]).sum())}
    (tables / "results.json").write_text(json.dumps(out, indent=2, default=float))
    per[["text_id", "ell", "prompt_name", "fold", "n_tokens"] + DETECTORS].to_parquet(
        p(cfg, "processed") / "persuade_scored_view.parquet")
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
