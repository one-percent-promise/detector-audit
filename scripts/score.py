"""Score datasets with the frozen pair. Resumable: cached text_ids are skipped.

  python -I scripts/score.py --datasets raid_human liang raid_ai persuade

PERSUADE is scored chunk by chunk in its frozen random order, and a `chunk-XX.done`
marker is written when a chunk is complete, so interim analyses can use complete
chunks only.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit.run import make_scorer, pair_tag, run_metadata, save_run, score_manifest  # noqa: E402


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--pair", default="primary")
    ap.add_argument("--chunks", type=int, nargs="*", default=None, help="PERSUADE chunks (default all)")
    args = ap.parse_args()

    cfg = load_config()
    proc = p(cfg, "processed")
    tag = pair_tag(cfg, args.pair)
    out_root = p(cfg, "scores") / tag
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{tag}"
    scorer = make_scorer(cfg, args.pair)
    meta = run_metadata(cfg, args.pair, scorer, {"run_id": run_id, "start": time.ctime(),
                                                   "datasets": args.datasets, "results": {}})
    save_run(cfg, run_id, meta)
    log(f"run {run_id} on {scorer.device} {scorer.dtype_name}")

    for ds in args.datasets:
        df = pd.read_parquet(proc / f"{ds}.parquet")
        if ds != "persuade":
            res = score_manifest(scorer, df, out_root / ds, run_id, log=log)
            log(f"{ds}: {res}")
            meta["results"][ds] = res
            save_run(cfg, run_id, meta)
            continue
        chunks = sorted(df["chunk"].unique()) if args.chunks is None else args.chunks
        for c in chunks:
            marker = out_root / ds / f"chunk-{c:02d}.done"
            if marker.exists():
                continue
            part = df[df["chunk"] == c]
            res = score_manifest(scorer, part, out_root / ds, run_id, log=log)
            marker.write_text(time.ctime())
            log(f"persuade chunk {c}: {res}")
            meta["results"][f"persuade_chunk_{c:02d}"] = res
            save_run(cfg, run_id, meta)
    meta["end"] = time.ctime()
    save_run(cfg, run_id, meta)
    log("all done")


if __name__ == "__main__":
    main()
