"""Loaders for the four data sources. Every loader returns a DataFrame with at least
`text_id`, `dataset`, `text`, `is_ai` (0 for human), plus source-specific metadata.

Text normalization: strip leading and trailing whitespace only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_raid(path: Path) -> pd.DataFrame:
    cols = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack",
            "domain", "generation"]
    df = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
    df = df[df["attack"] == "none"].copy()
    df["text"] = df["generation"].str.strip()
    df["is_ai"] = (df["model"] != "human").astype(int)
    df["text_id"] = "raid:" + df["id"]
    df["dataset"] = "raid_" + df["is_ai"].map({0: "human", 1: "ai"})
    return df[["text_id", "dataset", "text", "is_ai", "model", "domain", "decoding",
               "repetition_penalty", "source_id"]].reset_index(drop=True)


def load_persuade(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # IDs were mangled by Excel for a few rows, so the stable key is the row number.
    df = df.reset_index().rename(columns={"index": "row"})
    df["text_id"] = "persuade:" + df["row"].astype(str)
    df["text"] = df["full_text"].str.strip()
    df["ell"] = df["ell_status"].str.strip().map({"Yes": "ELL", "No": "other"}).fillna("missing")
    df["grade"] = df["grade_level"].str.strip().replace("", "missing")
    df["rater_score"] = pd.to_numeric(df["holistic_essay_score"], errors="coerce")
    df["is_ai"] = 0
    df["dataset"] = "persuade"
    return df[["text_id", "dataset", "text", "is_ai", "prompt_name", "task", "ell", "grade",
               "rater_score"]]


def load_liang(parquet_path: Path, hewlett_path: Path) -> pd.DataFrame:
    liang = pd.read_parquet(parquet_path)
    toefl = liang[liang["domain"] == "TOEFL_real_91"].reset_index(drop=True)
    toefl = pd.DataFrame({
        "text_id": [f"liang:TOEFL_real_91:{i}" for i in range(len(toefl))],
        "text": toefl["text"].str.strip(), "group": "TOEFL"})
    with open(hewlett_path) as fh:
        docs = [d["document"] for d in json.load(fh)]
    hew = pd.DataFrame({
        "text_id": [f"liang:Hewlett_real_88:{i}" for i in range(len(docs))],
        "text": [d.strip() for d in docs], "group": "Hewlett"})
    out = pd.concat([toefl, hew], ignore_index=True)
    out["is_ai"] = 0
    out["dataset"] = "liang"
    return out
