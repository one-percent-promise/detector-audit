"""Build the processed manifests and freeze the design numbers.

Steps (all seeded from configs/base.yaml):
 1. load the four sources and count tokens with the shared Qwen2.5 tokenizer
 2. apply the minimum length rule before any split, and log exclusions by group
 3. RAID: 70/30 split of eligible clean human texts, an AI pilot sample of 19 texts per generator (209),
    and 50 AI texts per generator for TPR
 4. PERSUADE: a 300-essay pilot set-aside (stratified by ELL x prompt, never reused),
    5 folds stratified by ELL x prompt x grade on all remaining essays, and a random
    scoring order in chunks of 1,000 so any set of complete chunks is a random sample
 5. write data/processed/*.parquet and results/tables/design.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit import data, stats  # noqa: E402


def stratified_take(df: pd.DataFrame, by: list[str], n: int, rng) -> pd.Index:
    """Proportional stratified sample of size n using largest remainder allocation."""
    sizes = df.groupby(by).size()
    quota = sizes / sizes.sum() * n
    alloc = np.floor(quota).astype(int)
    rest = n - alloc.sum()
    alloc[(quota - alloc).sort_values(ascending=False).index[:rest]] += 1
    take = []
    for key, k in alloc.items():
        if k == 0:
            continue
        key = key if isinstance(key, tuple) else (key,)
        mask = np.logical_and.reduce([df[c] == v for c, v in zip(by, key)])
        idx = df.index[mask]
        take.extend(rng.choice(idx, size=k, replace=False))
    return pd.Index(take)


def assign_folds(df: pd.DataFrame, by: list[str], k: int, rng) -> pd.Series:
    """Within each stratum, shuffle and deal folds round robin from a random offset."""
    folds = pd.Series(-1, index=df.index, dtype=int)
    for _, g in df.groupby(by):
        idx = rng.permutation(g.index.values)
        off = rng.integers(k)
        folds.loc[idx] = (off + np.arange(idx.size)) % k
    return folds


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    raw, out = p(cfg, "raw"), p(cfg, "processed")
    d = cfg["design"]
    from transformers import AutoTokenizer
    mp = cfg["models"]["primary"]
    tok = AutoTokenizer.from_pretrained(mp["base"], revision=mp["base_revision"])
    min_tok, max_tok = cfg["scoring"]["min_tokens"], cfg["scoring"]["max_tokens"]

    def add_tokens(df):
        df["n_tokens"] = [len(x) for x in tok(df["text"].tolist(), add_special_tokens=False).input_ids]
        df["eligible"] = df["n_tokens"] >= min_tok
        df["truncated"] = df["n_tokens"] > max_tok
        return df

    design = {"seed": cfg["seed"], "tokenizer": cfg["models"]["primary"]["base"],
              "min_tokens": min_tok, "max_tokens": max_tok}

    # ---------------- RAID
    raid = data.load_raid(raw / "raid_train_none.csv")
    human = add_tokens(raid[raid["is_ai"] == 0].copy())
    design["raid_human"] = {"total": len(human), "excluded_short": int((~human["eligible"]).sum()),
                            "excluded_by_domain": human.loc[~human["eligible"], "domain"].value_counts().to_dict(),
                            "share_truncated": round(float(human["truncated"].mean()), 4)}
    human = human[human["eligible"]].copy()
    perm = rng.permutation(human.index.values)
    n_cal = int(round(d["raid_cal_share"] * len(perm)))
    human["split"] = "holdout"
    human.loc[perm[:n_cal], "split"] = "cal"
    human.to_parquet(out / "raid_human.parquet")

    ai = raid[raid["is_ai"] == 1].copy()
    gens = sorted(ai["model"].unique())
    ai = ai.sample(frac=1.0, random_state=cfg["seed"])          # shuffle once, then take in order
    ai = add_tokens(ai.groupby("model", group_keys=False).head(400).copy())
    ai = ai[ai["eligible"]]
    pilot_per = int(np.ceil(d["pilot_raid_ai"] / len(gens)))
    ai["rank"] = ai.groupby("model").cumcount()
    ai_pilot = ai[ai["rank"] < pilot_per]
    ai_main = ai[(ai["rank"] >= pilot_per) & (ai["rank"] < pilot_per + d["raid_ai_per_generator"])]
    ai_pilot.drop(columns="rank").to_parquet(out / "raid_ai_pilot.parquet")
    ai_main.drop(columns="rank").to_parquet(out / "raid_ai.parquet")
    design["raid_ai"] = {"generators": gens, "pilot": len(ai_pilot), "main": len(ai_main)}

    # ---------------- Liang replication
    liang = add_tokens(data.load_liang(raw / "liang.parquet", raw / "hewlett.json"))
    design["liang"] = {g: {"total": int((liang["group"] == g).sum()),
                           "excluded_short": int(((liang["group"] == g) & ~liang["eligible"]).sum()),
                           "median_tokens": float(liang.loc[liang["group"] == g, "n_tokens"].median())}
                       for g in ["TOEFL", "Hewlett"]}
    liang[liang["eligible"]].to_parquet(out / "liang.parquet")

    # ---------------- PERSUADE
    per = add_tokens(data.load_persuade(raw / "persuade.csv"))
    design["persuade"] = {
        "total": len(per),
        "excluded_short": int((~per["eligible"]).sum()),
        "excluded_short_by_ell": per.loc[~per["eligible"], "ell"].value_counts().to_dict(),
        "share_truncated": round(float(per["truncated"].mean()), 4),
        "median_tokens_by_ell": per.groupby("ell")["n_tokens"].median().to_dict()}
    per = per[per["eligible"]].copy()
    pilot_idx = stratified_take(per, ["ell", "prompt_name"], d["pilot_persuade"], rng)
    per["pilot"] = per.index.isin(pilot_idx)
    per[per["pilot"]].to_parquet(out / "persuade_pilot.parquet")
    main = per[~per["pilot"]].copy()
    main["fold"] = assign_folds(main, ["ell", "prompt_name", "grade"], d["n_folds"], rng)
    order = rng.permutation(len(main))
    main["order"] = order
    main["chunk"] = main["order"] // d["persuade_chunk"]
    main.to_parquet(out / "persuade.parquet")
    design["persuade"].update({
        "pilot": int(per["pilot"].sum()),
        "pilot_by_ell": per.loc[per["pilot"], "ell"].value_counts().to_dict(),
        "audit": len(main), "audit_by_ell": main["ell"].value_counts().to_dict(),
        "chunks": int(main["chunk"].max() + 1),
        "fold_sizes": main["fold"].value_counts().sort_index().to_dict()})

    # ---------------- frozen design numbers
    a = d["alpha"]
    n_hold = len(human) - n_cal
    k = stats.conformal_rank(n_cal, a)
    ba, bb = stats.beta_params(n_cal, a)
    m = len(main)
    design["calibration"] = {
        "alpha": a, "n_cal": n_cal, "n_holdout": n_hold, "k": k, "beta": [ba, bb],
        "gate_interval_95": list(stats.betabinom_interval(n_hold, n_cal, a)),
        "h1_m_full": m,
        "h1_critical_full_holm_strictest": stats.betabinom_critical(m, n_cal, a, 0.05 / 4),
        "h1_critical_full_5pct": stats.betabinom_critical(m, n_cal, a, 0.05)}
    with open(p(cfg, "tables") / "design.json", "w") as fh:
        json.dump(design, fh, indent=2, default=int)
    print(json.dumps(design, indent=2, default=int))


if __name__ == "__main__":
    main()
