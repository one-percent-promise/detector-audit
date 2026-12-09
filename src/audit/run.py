"""Resumable scoring of a manifest into parquet part files, plus run metadata."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import ROOT
from .scores import summarize


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def pair_tag(cfg: dict, pair: str) -> str:
    m = cfg["models"][pair]
    return f"{m['base'].split('/')[-1].lower()}_{cfg['scoring']['dtype']}"


def make_scorer(cfg: dict, pair: str, device: str | None = None, dtype: str | None = None, **over):
    from .scorer import PairScorer
    m, s = cfg["models"][pair], cfg["scoring"]
    kw = dict(device=device or s["device"], dtype=dtype or s["dtype"], max_tokens=s["max_tokens"],
              token_budget=s["token_budget"], pad_multiple=s["pad_multiple"],
              vocab_chunk_tokens=s["vocab_chunk_tokens"], base_revision=m["base_revision"],
              instruct_revision=m["instruct_revision"])
    kw.update(over)
    return PairScorer(m["base"], m["instruct"], **kw)


def done_ids(out_dir: Path) -> set[str]:
    ids: set[str] = set()
    for f in out_dir.glob("part-*.parquet"):
        ids.update(pq.read_table(f, columns=["text_id"]).column("text_id").to_pylist())
    return ids


def write_part(out_dir: Path, rows: list[dict], run_id: str):
    if not rows:
        return
    table = pa.table({
        "text_id": [r["text_id"] for r in rows],
        "n_tokens": [r["n_tokens"] for r in rows],
        "n_used": [r["n_used"] for r in rows],
        "fastdetectgpt": [r["fastdetectgpt"] for r in rows],
        "binoculars": [r["binoculars"] for r in rows],
        "finite": [r["finite"] for r in rows],
        "ll": [r["ll"].astype(np.float32) for r in rows],
        "mu": [r["mu"].astype(np.float32) for r in rows],
        "var": [r["var"].astype(np.float32) for r in rows],
        "run_id": [run_id] * len(rows)})
    name = f"part-{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}.parquet"
    tmp = out_dir / (name + ".tmp")
    pq.write_table(table, tmp)
    tmp.rename(out_dir / name)


def score_manifest(scorer, df: pd.DataFrame, out_dir: Path, run_id: str,
                   flush_every: int = 256, log=print) -> dict:
    """Score texts in df (columns text_id, text) that are not cached yet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    have = done_ids(out_dir)
    todo = df[~df["text_id"].isin(have)]
    if todo.empty:
        return {"texts": 0, "tokens": 0, "seconds": 0.0, "nonfinite": 0}
    texts, ids = todo["text"].tolist(), todo["text_id"].tolist()
    enc, n_full = scorer.encode(texts)
    buf, n_done, tokens, nonfinite = [], 0, 0, 0
    t0 = time.time()
    batches = scorer.batches([len(x) for x in enc])
    for bi, idx in enumerate(batches):
        outs = scorer.score_ids([enc[i] for i in idx])
        for i, o in zip(idx, outs):
            o.update(summarize(o))
            o["text_id"], o["n_tokens"] = ids[i], n_full[i]
            nonfinite += int(not o["finite"])
            tokens += o["n_used"]
            buf.append(o)
        n_done += len(idx)
        if len(buf) >= flush_every:
            write_part(out_dir, buf, run_id)
            buf = []
            if scorer.device.type == "mps":     # release cached buffers so memory stays flat
                import torch
                torch.mps.empty_cache()
            el = time.time() - t0
            log(f"  {out_dir.name}: {n_done}/{len(todo)} texts, {tokens / el:.0f} tok/s, "
                f"{el / n_done:.3f} s/text, nonfinite={nonfinite}")
    write_part(out_dir, buf, run_id)
    if scorer.device.type == "mps":
        import torch
        torch.mps.empty_cache()
    return {"texts": n_done, "tokens": tokens, "seconds": time.time() - t0, "nonfinite": nonfinite}


def run_metadata(cfg: dict, pair: str, scorer, extra: dict) -> dict:
    import torch
    import transformers
    return {"pair": pair, "models": cfg["models"][pair], "scoring": cfg["scoring"],
            "device": str(scorer.device), "dtype": scorer.dtype_name, "head_fp32": scorer.head_fp32,
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "code_hash": code_hash(), **extra}


def save_run(cfg: dict, run_id: str, meta: dict):
    d = ROOT / cfg["paths"]["runs"]
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{run_id}.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
