"""Chart data for the presentation slides, rebuilt from the repo's caches and tables.

  python -I scripts/chart_data.py

Writes results/tables/chart_data.json with four blocks.
  hist          Fast-DetectGPT scores of the 9,328 RAID human calibration texts in bins of
                width 0.25 that close on the right and are anchored at the 1% threshold.
                Only adult web text, so no essay information. "p01" is the 0.1% quantile and
                "p999" the 99.9% quantile, the range the slide plots. The key names are kept
                so the slide build reads the file unchanged.
  gate          the Beta-Binomial(3998, 93, 9236) distribution of holdout flags at a correct
                threshold, its 95% interval and the observed counts.
  prompts_ell   ELL and other student flag rates per prompt at the essay thresholds, from
                results/tables/by_prompt_*.csv. Phones and driving has no ELL labels and is left out.
  gaps          the standardized within prompt ELL score gap from final.json, unmasked, with
                unknown words masked, and with the placebo mask.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import betabinom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit import stats  # noqa: E402
from audit.run import pair_tag  # noqa: E402
from audit.scores import load_scores  # noqa: E402

DETECTORS = ["fastdetectgpt", "binoculars"]
WIDTH = 0.25


def hist_block(cfg, tag, alpha):
    man = pd.read_parquet(p(cfg, "processed") / "raid_human.parquet", columns=["text_id", "split"])
    s = load_scores(p(cfg, "scores") / tag, "raid_human")
    cal = man.merge(s[["text_id", "fastdetectgpt"]], on="text_id", how="inner")
    x = np.sort(cal.loc[cal["split"] == "cal", "fastdetectgpt"].to_numpy(float))
    tau = stats.conformal_threshold(x, alpha)
    k_lo = math.ceil((tau - x[0]) / WIDTH) + 1
    k_hi = math.ceil((x[-1] - tau) / WIDTH)
    edges = tau + WIDTH * np.arange(-k_lo, k_hi + 1)
    idx = np.searchsorted(edges, x, side="left") - 1          # bin i holds (edges[i], edges[i+1]]
    counts = np.bincount(idx, minlength=len(edges) - 1)
    return {"n": int(x.size), "tau": float(tau), "edges": [round(float(e), 4) for e in edges],
            "counts": [int(c) for c in counts], "above": int((x > tau).sum()),
            "min": float(x[0]), "max": float(x[-1]),
            "p01": float(np.quantile(x, 0.001)), "p999": float(np.quantile(x, 0.999))}


def gate_block(tables):
    design = json.loads((tables / "design.json").read_text())["calibration"]
    gate = json.loads((tables / "gate.json").read_text())
    m = gate["n_holdout"]
    a, b = stats.beta_params(gate["n_cal"], gate["alpha"])
    lo, hi = stats.betabinom_interval(m, gate["n_cal"], gate["alpha"])
    assert [a, b] == design["beta"] and [lo, hi] == design["gate_interval_95"], "design numbers differ"
    xs = np.arange(10, 71)
    return {"x": [int(v) for v in xs], "pmf": [float(v) for v in betabinom.pmf(xs, m, a, b)],
            "mean": float(m * a / (a + b)), "lo": int(lo), "hi": int(hi),
            "fdg": int(gate["fastdetectgpt"]["gate"]["flags"]), "bino": int(gate["binoculars"]["gate"]["flags"])}


def prompts_block(tables):
    out = {}
    for det in DETECTORS:
        rows = list(csv.DictReader(open(tables / f"by_prompt_{det}.csv", newline="")))
        out[det] = {r["prompt"]: {"ell": float(r["ELL_cf_rate"]), "other": float(r["other_cf_rate"]),
                                  "ell_n": int(float(r["ELL_n"]))}
                    for r in rows if r["ELL_n"]}
    return out


def gaps_block(tables):
    mech = json.loads((tables / "final.json").read_text())["mechanism"]
    return {det: {k: mech[det][k]["gap"]["std_gap"] for k in ["unmasked", "oov_masked", "placebo"]}
            for det in DETECTORS}


def main():
    cfg = load_config()
    tag = pair_tag(cfg, "primary")
    tables = p(cfg, "tables")
    out = {"hist": hist_block(cfg, tag, cfg["design"]["alpha"]), "gate": gate_block(tables),
           "prompts_ell": prompts_block(tables), "gaps": gaps_block(tables)}
    res = json.loads((tables / "results.json").read_text())
    assert abs(out["hist"]["tau"] - res["fastdetectgpt"]["tau_raid"]) < 1e-12, "threshold differs from results.json"
    (tables / "chart_data.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {tables / 'chart_data.json'}")


if __name__ == "__main__":
    main()
