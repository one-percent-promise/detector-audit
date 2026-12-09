"""Pilot (E0). Uses only the 300 set-aside PERSUADE essays and the 209 pilot RAID AI texts.

Measures, for the primary pair on MPS:
  1. fp16 drift: scores of 30 texts in fp16 on MPS versus an fp32 CPU reference that loads
     the two models one at a time (both fp32 models do not fit in memory together),
     with the LM head in fp16 and in fp32
  2. throughput for three token budgets, then the full pilot sets at the chosen budget
  3. peak MPS memory, non-finite scores, and score direction (AUROC of RAID AI pilot texts
     versus the pilot essays, a sign check only)
  4. the projected time for the core run
Engineering decisions only. No audit text is scored here.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit.run import make_scorer, pair_tag, run_metadata, save_run, score_manifest  # noqa: E402
from audit.scores import from_arrays, load_scores  # noqa: E402
from audit.stats import auroc  # noqa: E402


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


@torch.inference_mode()
def fp32_reference(cfg, pair, ids_list):
    """fp32 CPU reference with the two models loaded one after the other."""
    from transformers import AutoModelForCausalLM
    m = cfg["models"][pair]
    hidden, heads = {}, {}
    for role in ["base", "instruct"]:
        model = AutoModelForCausalLM.from_pretrained(m[role], revision=m[f"{role}_revision"],
                                                     dtype=torch.float32).eval()
        dec = model.get_decoder()
        hidden[role] = [dec(input_ids=torch.tensor([x])).last_hidden_state[0] for x in ids_list]
        heads[role] = model.get_output_embeddings().weight.detach().clone()
        del model, dec
        gc.collect()
    out = []
    for i, x in enumerate(ids_list):
        lp_i = torch.log_softmax(hidden["instruct"][i] @ heads["instruct"].T, -1)
        p_b = torch.softmax(hidden["base"][i] @ heads["base"].T, -1)
        mu = (p_b * lp_i).sum(-1)
        var = (p_b * lp_i.square()).sum(-1) - mu.square()
        ll = lp_i[:-1].gather(-1, torch.tensor(x[1:])[:, None])[:, 0]
        out.append(from_arrays(ll.numpy(), mu.numpy(), var[:-1].numpy()))
    return out


def main():
    cfg = load_config()
    proc, tables = p(cfg, "processed"), p(cfg, "tables")
    pers = pd.read_parquet(proc / "persuade_pilot.parquet")
    ai = pd.read_parquet(proc / "raid_ai_pilot.parquet")
    report = {"pair": cfg["models"]["primary"]}

    # ---- 1. fp16 drift on 30 texts
    drift_texts = pd.concat([pers.sample(15, random_state=1), ai.sample(15, random_state=1)])["text"].tolist()
    sc = make_scorer(cfg, "primary")
    ids, _ = sc.encode(drift_texts)
    fp16 = [from_arrays(o["ll"], o["mu"], o["var"]) for o in sum((sc.score_ids([x]) for x in ids), [])]
    sc32h = make_scorer(cfg, "primary", head_fp32=True)
    del sc
    gc.collect(); torch.mps.empty_cache()
    fp16_headfp32 = [from_arrays(o["ll"], o["mu"], o["var"]) for o in sum((sc32h.score_ids([x]) for x in ids), [])]
    del sc32h
    gc.collect(); torch.mps.empty_cache()
    log("fp16 scores done, computing fp32 CPU reference")
    ref = fp32_reference(cfg, "primary", ids)
    f16, f16h, r = np.array(fp16), np.array(fp16_headfp32), np.array(ref)
    sd = r.std(0)
    report["drift"] = {
        "texts": len(ids),
        "nonfinite_fp16": int((~np.isfinite(f16)).sum()),
        "max_abs_fp16_head_fp16": {"fastdetectgpt": float(np.abs(f16 - r)[:, 0].max()), "binoculars": float(np.abs(f16 - r)[:, 1].max())},
        "max_abs_fp16_head_fp32": {"fastdetectgpt": float(np.abs(f16h - r)[:, 0].max()), "binoculars": float(np.abs(f16h - r)[:, 1].max())},
        "reference_sd": {"fastdetectgpt": float(sd[0]), "binoculars": float(sd[1])},
        "spearman_fp16_vs_ref": {k: float(pd.Series(f16[:, j]).corr(pd.Series(r[:, j]), method="spearman"))
                                 for j, k in enumerate(["fastdetectgpt", "binoculars"])}}
    log(json.dumps(report["drift"], indent=1))
    gc.collect()

    # ---- 2. throughput by token budget on 96 pilot essays (scores discarded)
    sample = pers.sample(96, random_state=2)["text"].tolist()
    speeds = {}
    for budget in [2048, 4096, 8192]:
        sc = make_scorer(cfg, "primary", token_budget=budget)
        sc.score_texts(sample[:16])                       # warm up shapes
        torch.mps.reset_peak_memory_stats() if hasattr(torch.mps, "reset_peak_memory_stats") else None
        _, st = sc.score_texts(sample)
        speeds[budget] = {"tok_per_s": st["tokens"] / st["seconds"], "s_per_text": st["seconds"] / st["texts"],
                          "driver_mem_gb": torch.mps.driver_allocated_memory() / 1e9}
        log(f"budget {budget}: {speeds[budget]}")
        del sc
        gc.collect(); torch.mps.empty_cache()
    report["budget_sweep"] = speeds
    best = max(speeds, key=lambda b: speeds[b]["tok_per_s"])
    report["chosen_token_budget"] = best

    # ---- 3. full pilot sets at the chosen budget
    sc = make_scorer(cfg, "primary", token_budget=best)
    tag = pair_tag(cfg, "primary")
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{tag}-pilot"
    out = p(cfg, "scores") / tag
    meta = run_metadata(cfg, "primary", sc, {"run_id": run_id, "start": time.ctime(), "results": {}})
    for name, df in [("persuade_pilot", pers), ("raid_ai_pilot", ai)]:
        meta["results"][name] = score_manifest(sc, df, out / name, run_id, log=log)
    meta["end"] = time.ctime()
    save_run(cfg, run_id, meta)
    report["pilot_runs"] = meta["results"]
    report["driver_mem_gb_after"] = torch.mps.driver_allocated_memory() / 1e9
    tok_s = sum(v["tokens"] for v in meta["results"].values()) / sum(v["seconds"] for v in meta["results"].values())
    report["pilot_tok_per_s"] = tok_s

    sp, sa = load_scores(out, "persuade_pilot"), load_scores(out, "raid_ai_pilot")
    report["direction_auroc_ai_vs_pilot_essays"] = {d: auroc(sa[d], sp[d]) for d in ["fastdetectgpt", "binoculars"]}

    # ---- 4. projection, using truncated token counts
    def toks(df):
        return int(np.minimum(df["n_tokens"], cfg["scoring"]["max_tokens"]).sum())
    tok = {"raid_human": toks(pd.read_parquet(proc / "raid_human.parquet")),
           "liang": toks(pd.read_parquet(proc / "liang.parquet")),
           "raid_ai": toks(pd.read_parquet(proc / "raid_ai.parquet")),
           "persuade": toks(pd.read_parquet(proc / "persuade.parquet"))}
    report["tokens_to_score"] = tok
    report["projected_hours"] = {k: v / tok_s / 3600 for k, v in tok.items()}
    first = (tok["raid_human"] + tok["liang"] + tok["raid_ai"]) / tok_s / 3600
    report["projected_hours_calibration_side"] = first
    report["fallback_rule"] = "switch to the 0.5B pair if the calibration side projects > 5 h"
    report["use_fallback"] = bool(first > 5)
    (tables / "pilot.json").write_text(json.dumps(report, indent=2))
    log(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
