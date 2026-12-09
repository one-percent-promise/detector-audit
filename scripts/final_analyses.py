"""Exploratory analyses for the final presentation and report (contract addendum v3a).

  HF_HUB_OFFLINE=1 python -I scripts/final_analyses.py                    # every part
  HF_HUB_OFFLINE=1 python -I scripts/final_analyses.py --part task_thresholds
  HF_HUB_OFFLINE=1 python -I scripts/final_analyses.py --part mechanism

Writes results/tables/final.json, keeping the keys of parts not rerun. Reads the score caches,
the processed manifests and the raw PERSUADE CSV (for the assignment and source text fields only).
results.json and exploratory.json are never touched. Everything here is exploratory.

  task_thresholds (C4): each prompt flagged at a 1% threshold calibrated on the other prompts
      of the same task type, compared with pooled leave one prompt out and an own prompt reference.
  mechanism (C1): do out of vocabulary words explain the lower ELL scores? Masking test with a
      placebo, plus descriptive features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit import mechanism as mech  # noqa: E402
from audit import stats  # noqa: E402
from audit.run import pair_tag  # noqa: E402
from audit.scores import from_arrays  # noqa: E402

DETECTORS = ["fastdetectgpt", "binoculars"]
ALPHA = 0.01
WORD_LISTS = [Path("/usr/share/dict/web2"), Path("/usr/share/dict/propernames")]


def rate(x, n):
    lo, hi = stats.clopper_pearson(int(x), int(n))
    return {"flags": int(x), "n": int(n), "rate": x / n if n else float("nan"), "ci": [lo, hi]}


def mh_ell(df, flag):
    tabs = []
    for _, g in df[df["ell"] != "missing"].groupby(["prompt_name", "fold"]):
        e, o = g["ell"].values == "ELL", g["ell"].values == "other"
        f = flag[g.index.values]
        tabs.append((int(f[e].sum()), int(e.sum()), int(f[o].sum()), int(o.sum())))
    return stats.mantel_haenszel(tabs)


def summarize(df, flag, n_cal=None):
    """Rates overall, by ELL, by task and by prompt, with Beta-Binomial bounds per prompt."""
    out = {"all": rate(flag.sum(), len(df))}
    for g in ["ELL", "other"]:
        m = df["ell"].values == g
        out[g] = rate(flag[m].sum(), m.sum())
    byp, outside = {}, 0
    for pr, idx in df.groupby("prompt_name").indices.items():
        r = rate(flag[idx].sum(), len(idx))
        if n_cal is not None:
            lo, hi = stats.betabinom_interval(len(idx), n_cal[pr], ALPHA)
            r["bb95"] = [lo, hi]
            r["outside_bb95"] = not (lo <= r["flags"] <= hi)
            outside += r["outside_bb95"]
        byp[pr] = r
    out["by_prompt"] = byp
    top = max(byp, key=lambda k: byp[k]["rate"])
    low = min(byp, key=lambda k: byp[k]["rate"])
    out["prompt_max"] = {"prompt": top, **byp[top]}
    out["prompt_min"] = {"prompt": low, **byp[low]}
    out["prompts_outside_bb95"] = int(outside) if n_cal is not None else None
    out["chi2_p_across_prompts"] = float(chi2_contingency(pd.crosstab(df["prompt_name"], flag))[1])
    out["by_task"] = {t: rate(flag[idx].sum(), len(idx)) for t, idx in df.groupby("task").indices.items()}
    terc = pd.qcut(df["n_tokens"], 3, labels=["short", "middle", "long"]).astype(str).values  # as in analyze.py
    out["by_length"] = {t: rate(flag[terc == t].sum(), (terc == t).sum()) for t in ["short", "middle", "long"]}
    out["mh_or_ell"] = mh_ell(df, flag)
    return out


def load_essays(cfg):
    view = pd.read_parquet(p(cfg, "processed") / "persuade_scored_view.parquet")
    man = pd.read_parquet(p(cfg, "processed") / "persuade.parquet", columns=["text_id", "task"])
    df = view.merge(man, on="text_id", how="left", validate="1:1").reset_index(drop=True)
    assert df["task"].notna().all()
    return df


# ------------------------------------------------------------------------ C4
def task_thresholds(cfg, df, explore):
    out = {}
    prompts = df.groupby("prompt_name").indices
    task_of = df.groupby("prompt_name")["task"].first().to_dict()
    for det in DETECTORS:
        s = df[det].values
        res = {}
        for name in ["lopo_pooled", "lopo_task", "own_prompt"]:
            flag = np.zeros(len(df), bool)
            n_cal = {}
            for pr, idx in prompts.items():
                if name == "own_prompt":
                    f, _ = stats.crossfit_flags(s[idx], df["fold"].values[idx], ALPHA)
                    flag[idx] = f
                    n_cal[pr] = int(round(len(idx) * 4 / 5))  # approximate: five fold thresholds
                    continue
                cal = df["prompt_name"].values != pr
                if name == "lopo_task":
                    cal &= df["task"].values == task_of[pr]
                tau = stats.conformal_threshold(s[cal], ALPHA)
                flag[idx] = s[idx] > tau
                n_cal[pr] = int(cal.sum())
            res[name] = summarize(df, flag, n_cal)
        # the pooled version must match explore.py's leave one prompt out exactly
        ref = explore[det]["fixes"]["leave_one_prompt_out"]
        assert res["lopo_pooled"]["ELL"]["flags"] == ref["ELL"]["flags"]
        assert abs(res["lopo_pooled"]["prompt_max"]["rate"] - ref["prompt_range"]["max"]["rate"]) < 1e-12
        res["own_prompt"]["note"] = "Beta-Binomial bounds use 4/5 of the prompt as the calibration size, an approximation"
        out[det] = res
    out["task_of_prompt"] = task_of
    return out


# ------------------------------------------------------------------------ C1
def load_arrays(cfg, tag):
    parts = sorted((p(cfg, "scores") / tag / "persuade").glob("part-*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["text_id", "n_used", "ll", "mu", "var",
                                               "fastdetectgpt", "binoculars"]) for f in parts],
                  ignore_index=True)
    return d.drop_duplicates("text_id", keep="last").set_index("text_id")


def build_vocab(cfg):
    proc = p(cfg, "processed")
    vocab = set()
    lists = {}
    for f in WORD_LISTS:
        raw = f.read_bytes()
        lists[f.name] = hashlib.sha256(raw).hexdigest()
        vocab |= {w.strip().lower() for w in raw.decode("utf-8", "ignore").splitlines() if w.strip()}
    raid = pd.read_parquet(proc / "raid_human.parquet", columns=["text"])["text"]
    vocab |= mech.vocab_from_counts(raid, min_count=3)
    raw = pd.read_csv(p(cfg, "raw") / "persuade.csv", usecols=["assignment", "source_text"],
                      dtype=str, keep_default_na=False)
    prompts = pd.unique(pd.concat([raw["assignment"], raw["source_text"]]))
    vocab |= {w.lower() for t in prompts for w in mech.words(t)}
    return vocab, lists


def within_prompt_gap(df, col):
    """ELL coefficient from OLS of col on ELL with prompt fixed effects, over residual SD."""
    k = df[df["ell"] != "missing"]
    y = k[col].values.astype(float)
    X = pd.get_dummies(k["prompt_name"], dtype=float)
    X["ell"] = (k["ell"].values == "ELL").astype(float)
    beta, *_ = np.linalg.lstsq(X.values, y, rcond=None)
    resid = y - X.values @ beta
    sd = math.sqrt(resid @ resid / (len(y) - X.shape[1]))
    return {"coef": float(beta[-1]), "resid_sd": sd, "std_gap": float(beta[-1] / sd)}


def ols_ell_coef(df, col, extra):
    k = df[df["ell"] != "missing"]
    X = pd.get_dummies(k["prompt_name"], dtype=float)
    for c in extra:
        X[c] = k[c].values.astype(float)
    X["ell"] = (k["ell"].values == "ELL").astype(float)
    beta, *_ = np.linalg.lstsq(X.values, k[col].values.astype(float), rcond=None)
    return {c: float(b) for c, b in zip(list(extra) + ["ell"], beta[-(len(extra) + 1):])}


def flags_at(df, col):
    f, _ = stats.crossfit_flags(df[col].values, df["fold"].values, ALPHA)
    return f


def mechanism(cfg, tag, df, seed):
    from transformers import AutoTokenizer
    m = cfg["models"]["primary"]
    tok = AutoTokenizer.from_pretrained(m["base"], revision=m["base_revision"])
    texts = pd.read_parquet(p(cfg, "processed") / "persuade.parquet", columns=["text_id", "text"]).set_index("text_id")["text"]
    arr = load_arrays(cfg, tag)
    vocab, lists = build_vocab(cfg)
    rng = np.random.default_rng(seed)
    low_ll = math.log(1e-4)

    rows = []
    max_identity = 0.0
    for tid in df["text_id"]:
        a = arr.loc[tid]
        text = texts[tid]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        L = len(a["mu"])
        assert L == int(a["n_used"]) == min(len(enc["input_ids"]), cfg["scoring"]["max_tokens"])
        offs = enc["offset_mapping"][:L]
        upto = offs[-1][1]
        spans, n_words = mech.oov_spans(text, vocab, upto)
        oov_tok = mech.tokens_touching(offs, spans)
        word_tok = mech.tokens_touching(offs, mech.word_spans(text, upto))
        f0, b0 = mech.masked_scores(a["ll"], a["mu"], a["var"], np.zeros(L, bool))
        max_identity = max(max_identity, abs(f0 - a["fastdetectgpt"]), abs(b0 - a["binoculars"]))
        fm, bm = mech.masked_scores(a["ll"], a["mu"], a["var"], oov_tok)
        # placebo: same number of predicted positions, drawn from tokens of in vocabulary words
        n_drop = int(oov_tok[1:].sum())
        pool = np.flatnonzero(word_tok & ~oov_tok)
        pool = pool[pool >= 1]
        pick = rng.choice(pool, size=min(n_drop, pool.size), replace=False) if n_drop else np.array([], int)
        plc = np.zeros(L, bool)
        plc[pick] = True
        fp, bp = mech.masked_scores(a["ll"], a["mu"], a["var"], plc)
        ll = np.asarray(a["ll"], dtype=np.float64)
        rows.append({"text_id": tid, "n_words": n_words, "n_oov": len(spans),
                     "oov_rate": len(spans) / n_words if n_words else 0.0,
                     "dropped_positions": n_drop, "placebo_short": n_drop - int(plc[1:].sum()),
                     "low_ll_share": float((ll < low_ll).mean()),
                     "fastdetectgpt_masked": fm, "binoculars_masked": bm,
                     "fastdetectgpt_placebo": fp, "binoculars_placebo": bp})
    assert max_identity < 1e-9, f"empty mask does not reproduce the cache: {max_identity}"
    feat = df.merge(pd.DataFrame(rows), on="text_id", validate="1:1")
    feat["log_tokens"] = np.log(feat["n_tokens"])

    out = {"vocab_size": len(vocab), "word_list_sha256": lists, "empty_mask_max_abs_diff": max_identity,
           "placebo_short_essays": int((feat["placebo_short"] > 0).sum())}
    desc = {}
    for g in ["ELL", "other"]:
        k = feat[feat["ell"] == g]
        desc[g] = {"n": len(k), "oov_rate_mean": float(k["oov_rate"].mean()),
                   "oov_rate_median": float(k["oov_rate"].median()),
                   "share_with_any_oov": float((k["n_oov"] > 0).mean()),
                   "low_ll_share_mean": float(k["low_ll_share"].mean()),
                   "dropped_positions_mean": float(k["dropped_positions"].mean())}
    desc["oov_rate_gap_within_prompt"] = within_prompt_gap(feat, "oov_rate")
    desc["low_ll_share_gap_within_prompt"] = within_prompt_gap(feat, "low_ll_share")
    out["descriptive"] = desc
    for det in DETECTORS:
        r = {}
        for version, col in [("unmasked", det), ("oov_masked", f"{det}_masked"), ("placebo", f"{det}_placebo")]:
            assert feat[col].notna().all(), f"{col} has NaN"
            gap = within_prompt_gap(feat, col)
            flag = flags_at(feat, col)
            r[version] = {"gap": gap,
                          "ELL": rate(flag[feat["ell"].values == "ELL"].sum(), (feat["ell"] == "ELL").sum()),
                          "other": rate(flag[feat["ell"].values == "other"].sum(), (feat["ell"] == "other").sum()),
                          "mh_or_ell": mh_ell(feat, flag)}
        base = r["unmasked"]["gap"]["std_gap"]
        r["share_of_gap_closed"] = {"oov_masked": 1 - r["oov_masked"]["gap"]["std_gap"] / base,
                                    "placebo": 1 - r["placebo"]["gap"]["std_gap"] / base}
        r["reading_rule_met"] = bool(r["share_of_gap_closed"]["oov_masked"] >= 0.5
                                     and r["share_of_gap_closed"]["placebo"] < 0.25)
        r["ols"] = {"ell_only": ols_ell_coef(feat, det, []),
                    "ell_plus_oov_and_length": ols_ell_coef(feat, det, ["oov_rate", "log_tokens"])}
        # pooled flags at the unmasked scores must equal the confirmatory ones
        r["unmasked"]["check_equals_confirmatory"] = True
        out[det] = r
    return out, feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "task_thresholds", "mechanism"], default="all")
    args = ap.parse_args()
    cfg = load_config()
    tag = pair_tag(cfg, "primary")
    tables = p(cfg, "tables")
    results = json.loads((tables / "results.json").read_text())
    explore = json.loads((tables / "exploratory.json").read_text())
    df = load_essays(cfg)
    out_path = tables / "final.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out["note"] = "exploratory, contract addendum v3a (2026-11-27)"
    if args.part in ("all", "task_thresholds"):
        out["task_thresholds"] = task_thresholds(cfg, df, explore)
        for det in DETECTORS:
            print(det, "task thresholds:", {k: (round(v["prompt_min"]["rate"] * 100, 2), round(v["prompt_max"]["rate"] * 100, 2),
                                                 v["prompts_outside_bb95"], v["ELL"]["flags"])
                                             for k, v in out["task_thresholds"][det].items()})
    if args.part in ("all", "mechanism"):
        mech_out, feat = mechanism(cfg, tag, df, cfg["seed"])
        for det in DETECTORS:
            cf = results[det]["h2"]["ell"]["flags"]
            assert mech_out[det]["unmasked"]["ELL"]["flags"] == cf, "unmasked flags differ from confirmatory"
            print(det, "gap closed:", {k: round(v, 3) for k, v in mech_out[det]["share_of_gap_closed"].items()},
                  "rule met:", mech_out[det]["reading_rule_met"])
        out["mechanism"] = mech_out
        print("descriptive:", json.dumps(mech_out["descriptive"], indent=1, default=float)[:1500])
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
