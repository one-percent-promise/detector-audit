"""Two descriptive counts that the final report cites and no other table holds.

  python -I scripts/report_numbers.py

Reads the processed PERSUADE manifest of the 25,696 audit essays and writes
results/tables/report_numbers.json with
  own_prompt_calibration_size  the number of essays each same prompt threshold is calibrated
                               on, which is that prompt's essays in the other four folds
                               (final_analyses.py, own prompt reference), min and max over
                               prompts and folds
  shortest_audit_essay_tokens  the length of the shortest audit essay in Qwen tokens, before
                               the 512 token cut
Both are aggregate counts with no essay level information.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402


def main():
    cfg = load_config()
    man = pd.read_parquet(p(cfg, "processed") / "persuade.parquet",
                          columns=["text_id", "prompt_name", "fold", "n_tokens"])
    design = json.loads((p(cfg, "tables") / "design.json").read_text())
    assert len(man) == design["persuade"]["audit"], "manifest is not the audit set"
    per_prompt = man.groupby("prompt_name").size()
    per_cell = man.groupby(["prompt_name", "fold"]).size()
    sizes = [int(per_prompt[pr] - n) for (pr, _), n in per_cell.items()]
    out = {
        "note": "Descriptive counts cited in the final report, from the processed audit manifest.",
        "audit_essays": int(len(man)),
        "own_prompt_calibration_size": {"min": min(sizes), "max": max(sizes)},
        "shortest_audit_essay_tokens": int(man["n_tokens"].min()),
    }
    (p(cfg, "tables") / "report_numbers.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
