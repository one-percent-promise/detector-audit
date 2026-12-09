"""Independent recompute of the headline numbers from the raw caches.

  python -I checks/independent_recompute.py .        # run from the repo root

It does NOT import the repo's audit package. It reimplements the threshold, the gate interval,
the cross fitting, the Mantel-Haenszel odds ratio and leave one prompt out from scratch, reads
the parquet caches and the processed manifests only, and compares its answers with
results/tables/results.json and exploratory.json. It writes nothing. Needs the local data and
score caches, which are not in the repository."""
import glob, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import betaln, gammaln

ROOT = Path(sys.argv[1]); TAG = "qwen2.5-1.5b_float16"
R = json.loads((ROOT / "results/tables/results.json").read_text())
E = json.loads((ROOT / "results/tables/exploratory.json").read_text())
fails = []
def check(name, mine, theirs, tol=0.0):
    ok = (mine == theirs) if tol == 0 else abs(mine - theirs) <= tol
    print(f"{'OK ' if ok else 'BAD'} {name}: mine={mine} repo={theirs}")
    if not ok: fails.append(name)

def scores(ds, arrays=False):
    cols = ["text_id", "fastdetectgpt", "binoculars"] + (["ll", "mu", "var"] if arrays else [])
    parts = sorted(glob.glob(str(ROOT / f"results/scores/{TAG}/{ds}/part-*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in parts], ignore_index=True)
    return d.drop_duplicates("text_id", keep="last")

def man(name): return pd.read_parquet(ROOT / f"data/processed/{name}.parquet").drop(columns=["text"])
def tau(s, a=0.01):
    s = np.sort(np.asarray(s, float)); n = s.size; k = math.ceil((n + 1) * (1 - a)); return s[k - 1]

# ---- 1. stored scores equal my own formula on the per-token arrays (random 400 essays)
per_s = scores("persuade", arrays=True)
rng = np.random.default_rng(0)
idx = rng.choice(len(per_s), 400, replace=False)
dmax_f = dmax_b = 0.0
for i in idx:
    ll, mu, var = (np.asarray(per_s.iloc[i][c], np.float64) for c in ["ll", "mu", "var"])
    L = mu.size
    f = (ll.sum() - mu[:L-1].sum()) / math.sqrt(var.sum())
    b = -((-ll.mean()) / (-mu.mean()))
    dmax_f = max(dmax_f, abs(f - per_s.iloc[i]["fastdetectgpt"])); dmax_b = max(dmax_b, abs(b - per_s.iloc[i]["binoculars"]))
check("score formula max abs diff FDG < 1e-9", dmax_f < 1e-9, True); check("score formula max abs diff Bino < 1e-9", dmax_b < 1e-9, True)
per_s = per_s.drop(columns=["ll", "mu", "var"])

# ---- 2. RAID threshold, gate, beta-binomial interval
raid = man("raid_human").merge(scores("raid_human"), on="text_id")
ai = pd.concat([man("raid_ai").merge(scores("raid_ai"), on="text_id"),
                man("raid_ai_pilot").merge(scores("raid_ai_pilot"), on="text_id")])
cal, hold = raid[raid.split == "cal"], raid[raid.split == "holdout"]
check("n_cal", len(cal), 9328); check("n_holdout", len(hold), 3998); check("n_ai", len(ai), 759)
n = len(cal); k = math.ceil((n + 1) * 0.99); a_, b_ = n + 1 - k, k
m = len(hold); x = np.arange(m + 1)
logpmf = gammaln(m + 1) - gammaln(x + 1) - gammaln(m - x + 1) + betaln(x + a_, m - x + b_) - betaln(a_, b_)
cdf = np.cumsum(np.exp(logpmf))
lo, hi = int(np.searchsorted(cdf, 0.025)), int(np.searchsorted(cdf, 0.975))
check("gate interval", [lo, hi], [26, 55]); check("k", k, 9236)
for det in ["fastdetectgpt", "binoculars"]:
    t = tau(cal[det]); r = R[det]
    check(f"{det} tau_raid", t, r["tau_raid"], 1e-12)
    check(f"{det} cal texts above tau", int((cal[det] > t).sum()), 92)
    check(f"{det} gate flags", int((hold[det] > t).sum()), r["gate"]["flags"])
    check(f"{det} TPR raid ai", round(float((ai[det] > t).mean()), 4), round(r["tpr_raid_ai"]["rate"], 4))
    # AUROC by Mann-Whitney ranks
    allv = np.r_[ai[det].values, hold[det].values]; ranks = pd.Series(allv).rank().values
    na, nh = len(ai), len(hold); au = (ranks[:na].sum() - na * (na + 1) / 2) / (na * nh)
    check(f"{det} AUROC raid", round(au, 6), round(r["auroc_raid"], 6))

# ---- 3. PERSUADE: H1, cross-fit H2, MH OR, length terciles, agreement
per = man("persuade").merge(per_s, on="text_id")
check("audit essays", len(per), 25696); check("ELL n", int((per.ell == "ELL").sum()), 2216)
check("other n", int((per.ell == "other").sum()), 22193); check("missing n", int((per.ell == "missing").sum()), 1287)
cf = {}
for det in ["fastdetectgpt", "binoculars"]:
    r = R[det]; t = tau(cal[det])
    check(f"{det} H1 flags", int((per[det] > t).sum()), r["h1"]["flags"])
    fl = np.zeros(len(per), bool)
    for f in sorted(per.fold.unique()):
        tt = tau(per.loc[per.fold != f, det]); sel = (per.fold == f).values; fl[sel] = per.loc[sel, det].values > tt
    cf[det] = fl
    ell, oth = (per.ell == "ELL").values, (per.ell == "other").values
    check(f"{det} cf all rate", round(fl.mean(), 6), round(r["by_ell"]["cf"]["all"]["rate"], 6))
    check(f"{det} ELL flags", int(fl[ell].sum()), r["h2"]["ell"]["flags"])
    check(f"{det} other rate", round(fl[oth].mean(), 6), round(r["by_ell"]["cf"]["other"]["rate"], 6))
    # MH OR by hand within prompt x fold
    num = den = 0.0
    d = per[per.ell != "missing"].assign(fl=fl[(per.ell != "missing").values])
    for _, g in d.groupby(["prompt_name", "fold"]):
        e, o = g[g.ell == "ELL"], g[g.ell == "other"]
        A, B, C, D = e.fl.sum(), len(e) - e.fl.sum(), o.fl.sum(), len(o) - o.fl.sum(); N = len(g)
        if N: num += A * D / N; den += B * C / N
    check(f"{det} MH OR", round(num / den, 6), round(r["h2"]["mh_or"]["or"], 6))
    terc = pd.qcut(per.n_tokens, 3, labels=["short", "middle", "long"])
    for tname in ["short", "long"]:
        check(f"{det} tercile {tname} rate", round(fl[(terc == tname).values].mean(), 6),
              round(r["by_length_tercile"][tname]["all"]["rate"], 6))
check("both flag cf", int((cf["fastdetectgpt"] & cf["binoculars"]).sum()), R["agreement"]["both_flag_cf"])
check("spearman", round(per.fastdetectgpt.corr(per.binoculars, method="spearman"), 6), round(R["agreement"]["spearman_scores_persuade"], 6))
check("ELL median tokens", float(per.loc[per.ell == "ELL", "n_tokens"].median()), 377.0)
check("other median tokens", float(per.loc[per.ell == "other", "n_tokens"].median()), 437.0)

# ---- 4. leave one prompt out (exploratory headline)
for det, top in [("fastdetectgpt", 0.0317), ("binoculars", 0.0436)]:
    rates = {}
    for pr in per.prompt_name.unique():
        tt = tau(per.loc[per.prompt_name != pr, det]); g = per[per.prompt_name == pr]; rates[pr] = (g[det] > tt).mean()
    check(f"{det} LOPO max", round(max(rates.values()), 4), top); check(f"{det} LOPO min", round(min(rates.values()), 4), 0.0)
print("\nFAILS:", fails if fails else "none")
