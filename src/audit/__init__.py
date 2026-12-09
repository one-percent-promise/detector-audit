"""Audit of AI-text detector false positive rates on student essays (DSC 261, Fall 2026)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "configs" / "base.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["root"] = ROOT
    return cfg


def p(cfg: dict, key: str) -> Path:
    """Absolute path for a key under `paths`."""
    out = ROOT / cfg["paths"][key]
    out.mkdir(parents=True, exist_ok=True)
    return out
