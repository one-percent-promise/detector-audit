"""Exploratory analyses added after the confirmatory run (decision log entry 12).

  python -I scripts/explore.py
Reads only the essay score view written by analyze.py and the processed PERSUADE manifest, and
writes results/tables/exploratory.json. Nothing here is confirmatory: under contract v2 any
analysis chosen after looking at audit scores is exploratory. Cells with fewer than 10 essays
are suppressed, as in analyze.py.

  1. Essay quality: flag rates by the raters' holistic score, and the ELL odds ratio after
     matching on that score within prompt and fold.
  2. Fixes from the proposal, tried on the cached scores at the 1% target:
     length bins, leave one prompt out, and separate ELL thresholds (reference only).
  3. Flag rates by grade and by task type, independent prompts versus prompts built on a source text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit import stats  # noqa: E402

DETECTORS = ["fastdetectgpt", "binoculars"]
MIN_CELL = 10


def rate(x, n):
    lo, hi = stats.clopper_pearson(int(x), int(n))
    return {"flags": int(x), "n": int(n), "rate": x / n if n else float("nan"), "ci": [lo, hi]}


def group_rates(flags, df, col, keys=None):
    """Flag rate for each level of df[col], suppressing levels with fewer than MIN_CELL essays."""
    out = {}
    for k in keys if keys is not None else sorted(df[col].unique()):
        m = (df[col] == k).values
        if m.sum() >= MIN_CELL:
            out[str(k)] = rate(flags[m].sum(), m.sum())
    return out


def ell_tables(flags, df, by):
    """(ELL flags, ELL n, other flags, other n) within each stratum, known ELL status only."""
    tabs = []
    known = (df["ell"] != "missing").values
    for _, idx in df[known].groupby(by).indices.items():
        rows = np.flatnonzero(known)[idx]
        e = rows[(df["ell"].values[rows] == "ELL")]
        o = rows[(df["ell"].values[rows] == "other")]
        tabs.append((int(flags[e].sum()), len(e), int(flags[o].sum()), len(o)))
    return tabs


def summarize(flags, df):
    """What a calibration scheme does: pooled, ELL and other rates, spread over prompts and length."""
    out = {"all": rate(flags.sum(), len(flags))}
    out.update({g: v for g, v in group_rates(flags, df, "ell", ["ELL", "other"]).items()})
    pr = group_rates(flags, df, "prompt_name")
    lo = min(pr, key=lambda k: pr[k]["rate"])
    hi = max(pr, key=lambda k: pr[k]["rate"])
    out["prompt_range"] = {"min": {"prompt": lo, **pr[lo]}, "max": {"prompt": hi, **pr[hi]}}
    out["by_prompt"] = pr
    x = np.array([pr[k]["flags"] for k in pr]); n = np.array([pr[k]["n"] for k in pr])
    out["prompt_heterogeneity_chi2_p"] = float(chi2_contingency(np.c_[x, n - x])[1])
    out["by_task"] = group_rates(flags, df, "task")
    out["by_length"] = group_rates(flags, df, "length", ["short", "middle", "long"])
    return out


def main():
    cfg = load_config()
    a = cfg["design"]["alpha"]
    proc, tables = p(cfg, "processed"), p(cfg, "tables")
    view = pd.read_parquet(proc / "persuade_scored_view.parquet")
    man = pd.read_parquet(proc / "persuade.parquet", columns=["text_id", "grade", "rater_score", "task"])
    df = view.merge(man, on="text_id", how="left", validate="one_to_one")
    assert len(df) == len(view) and df["rater_score"].notna().all()
    df["length"] = pd.qcut(df["n_tokens"], 3, labels=["short", "middle", "long"]).astype(str)
    df = df.reset_index(drop=True)
    confirmed = json.loads((tables / "results.json").read_text())
    folds, prompts = df["fold"].values, df["prompt_name"].values

    out = {"alpha": a, "essays": len(df), "note": "exploratory, added after the confirmatory run"}
    out["prompt_task"] = df.groupby("prompt_name")["task"].first().to_dict()
    out["ell_by_task"] = {t: int(((df["task"] == t) & (df["ell"] == "ELL")).sum()) for t in sorted(df["task"].unique())}
    # essay quality summary by ELL status (independent of the detector)
    out["rater_score_by_ell"] = {g: {"mean": float(d["rater_score"].mean()),
                                     "median": float(d["rater_score"].median()),
                                     "share_4_plus": float((d["rater_score"] >= 4).mean()), "n": len(d)}
                                 for g, d in df.groupby("ell") if g in ("ELL", "other")}
    out["median_tokens_by_rater_score"] = {str(k): float(v) for k, v in df.groupby("rater_score")["n_tokens"].median().items()}
    out["rater_score_counts_by_ell"] = {
        g: {str(s): int(n) for s, n in d["rater_score"].value_counts().sort_index().items() if n >= MIN_CELL}
        for g, d in df.groupby("ell") if g in ("ELL", "other")}

    for det in DETECTORS:
        s = df[det].values
        r = {}
        base, _ = stats.crossfit_flags(s, folds, a)
        # the cross-fitted flags must be the ones the confirmatory run used
        assert int(base[(df["ell"] == "ELL").values].sum()) == confirmed[det]["h2"]["ell"]["flags"]
        assert int(base.sum()) == confirmed[det]["by_ell"]["cf"]["all"]["flags"]

        # ---- 1. essay quality
        r["by_rater_score"] = {}
        for sc in sorted(df["rater_score"].unique()):
            m = (df["rater_score"] == sc).values
            cell = {"all": rate(base[m].sum(), m.sum())}
            cell.update(group_rates(base[m], df[m], "ell", ["ELL", "other"]))
            r["by_rater_score"][str(sc)] = cell
        mh = {}
        for name, by in [("prompt_fold", ["prompt_name", "fold"]),
                         ("prompt_fold_score", ["prompt_name", "fold", "rater_score"]),
                         ("prompt_fold_length", ["prompt_name", "fold", "length"]),
                         ("prompt_fold_score_length", ["prompt_name", "fold", "rater_score", "length"])]:
            mh[name] = stats.mantel_haenszel(ell_tables(base, df, by))
        assert abs(mh["prompt_fold"]["or"] - confirmed[det]["h2"]["mh_or"]["or"]) < 1e-9
        r["mh_or_ell"] = mh

        # ---- 2. fixes, all at the 1% target
        fixes = {"pooled": base}
        # (a) thresholds within length thirds, cross-fitted on the same folds
        f = np.zeros(len(df), bool)
        for t in ["short", "middle", "long"]:
            m = (df["length"] == t).values
            f[m], _ = stats.crossfit_flags(s[m], folds[m], a)
        fixes["length_bins"] = f
        # (b) leave one prompt out: each prompt gets the threshold from all other prompts
        f = np.zeros(len(df), bool)
        for pr in np.unique(prompts):
            m = prompts == pr
            f[m] = s[m] > stats.conformal_threshold(s[~m], a)
        fixes["leave_one_prompt_out"] = f
        # (c) separate thresholds for ELL, other and missing status, reference only
        f = np.zeros(len(df), bool)
        for g in df["ell"].unique():
            m = (df["ell"] == g).values
            f[m], _ = stats.crossfit_flags(s[m], folds[m], a)
        fixes["separate_ell"] = f
        r["fixes"] = {}
        for name, fl in fixes.items():
            r["fixes"][name] = summarize(fl, df)
            r["fixes"][name]["mh_or_ell"] = stats.mantel_haenszel(ell_tables(fl, df, ["prompt_name", "fold"]))

        # ---- 3. grade
        r["by_grade"] = {}
        for gr in ["6", "8", "9", "10", "11", "12"]:
            m = (df["grade"] == gr).values
            cell = {"all": rate(base[m].sum(), m.sum())} if m.sum() >= MIN_CELL else {}
            cell.update(group_rates(base[m], df[m], "ell", ["ELL", "other"]))
            r["by_grade"][gr] = cell
        out[det] = r

    (tables / "exploratory.json").write_text(json.dumps(out, indent=2, default=float))
    for det in DETECTORS:
        r = out[det]
        print(f"\n== {det}")
        print(" rate by score:", {k: (v['all']['flags'], round(100 * v['all']['rate'], 2)) for k, v in r["by_rater_score"].items()})
        print(" MH OR:", {k: [round(v[x], 2) for x in ("or", "lo", "hi")] for k, v in r["mh_or_ell"].items()})
        for name, v in r["fixes"].items():
            print(f" {name:22s} all {100 * v['all']['rate']:.2f}% ELL {v['ELL']['flags']} {100 * v['ELL']['rate']:.2f}% "
                  f"other {100 * v['other']['rate']:.2f}% | prompts {100 * v['prompt_range']['min']['rate']:.2f}"
                  f"-{100 * v['prompt_range']['max']['rate']:.2f}% | length "
                  + " ".join(f"{100 * v['by_length'][t]['rate']:.2f}" for t in ["short", "middle", "long"])
                  + f" | OR {v['mh_or_ell']['or']:.2f}")
        print(" grade:", {g: round(100 * v["all"]["rate"], 2) for g, v in r["by_grade"].items() if "all" in v})
    print("\nrater score by ELL:", out["rater_score_by_ell"])


if __name__ == "__main__":
    main()
