"""Correctness checks run before the long scoring job (results go to docs/pilot_report.md).

1. Formula check: our shared-pass scorer versus the official Binoculars and Fast-DetectGPT
   functions (vendored verbatim in official_reference.py) on 20 pilot texts, using the
   Qwen2.5-0.5B pair in fp32 on CPU, where full logits fit in memory.
2. Batching check: batched versus one-text-at-a-time scores with the same scorer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from audit import load_config, p  # noqa: E402
from audit.run import make_scorer  # noqa: E402
from audit.scores import from_arrays  # noqa: E402
import official_reference as off  # noqa: E402


def main():
    cfg = load_config()
    proc = p(cfg, "processed")
    texts = pd.concat([
        pd.read_parquet(proc / "persuade_pilot.parquet").sample(10, random_state=0),
        pd.read_parquet(proc / "raid_ai_pilot.parquet").sample(10, random_state=0)])["text"].tolist()

    sc = make_scorer(cfg, "check", device="cpu", dtype="float32")
    tok = sc.tok
    assert tok("hi there").input_ids == tok("hi there", add_special_tokens=False).input_ids, \
        "tokenizer adds special tokens"
    ids, _ = sc.encode(texts)

    # ours, batched
    ours_b = []
    for idx in sc.batches([len(x) for x in ids]):
        for i, o in zip(idx, sc.score_ids([ids[i] for i in idx])):
            ours_b.append((i, from_arrays(o["ll"], o["mu"], o["var"])))
    ours_b = dict(ours_b)
    # ours, one at a time
    ours_1 = {i: from_arrays(**{k: v for k, v in sc.score_ids([ids[i]])[0].items() if k != "n_used"})
              for i in range(len(ids))}

    # official, one text at a time on full logits
    rows = []
    with torch.inference_mode():
        for i, x in enumerate(ids):
            # same 512-token ids the official code would get from tokenizer(..., max_length=512)
            enc = transformers.BatchEncoding({"input_ids": torch.tensor([x]),
                                              "attention_mask": torch.ones(1, len(x), dtype=torch.long)})
            lo =sc.base(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits.float()
            lp = sc.instr(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits.float()
            ppl = off.perplexity(enc, lp)
            xppl = off.entropy(lo, lp, enc, tok.pad_token_id)
            bino = -float(ppl[0] / xppl[0])
            fdg = off.get_sampling_discrepancy_analytic(lo[:, :-1], lp[:, :-1], enc.input_ids[:, 1:])
            rows.append({"i": i, "n": len(x), "fdg_official": fdg, "bino_official": bino,
                         "fdg_ours": ours_b[i][0], "bino_ours": ours_b[i][1],
                         "fdg_ours_unbatched": ours_1[i][0], "bino_ours_unbatched": ours_1[i][1]})
    df = pd.DataFrame(rows)
    res = {
        "texts": len(df), "pair": cfg["models"]["check"], "device": "cpu", "dtype": "float32",
        "max_abs_diff_fdg_vs_official": float((df.fdg_ours - df.fdg_official).abs().max()),
        "max_abs_diff_bino_vs_official": float((df.bino_ours - df.bino_official).abs().max()),
        "max_abs_diff_fdg_batched_vs_unbatched": float((df.fdg_ours - df.fdg_ours_unbatched).abs().max()),
        "max_abs_diff_bino_batched_vs_unbatched": float((df.bino_ours - df.bino_ours_unbatched).abs().max()),
        "fdg_range": [float(df.fdg_official.min()), float(df.fdg_official.max())],
        "bino_range": [float(df.bino_official.min()), float(df.bino_official.max())]}
    out = p(cfg, "tables") / "check_official.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(df.round(5).to_string())


if __name__ == "__main__":
    main()
