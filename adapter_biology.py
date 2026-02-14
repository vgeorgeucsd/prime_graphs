# prime_graphs/adapter_biology.py
from __future__ import annotations
from pathlib import Path
import pandas as pd


def trrust_to_edges_csv(trrust_edges_csv: str, out_csv: str) -> None:
    df = pd.read_csv(trrust_edges_csv)
    # tolerate both naming conventions
    if {"TF", "target"} <= set(df.columns):
        src, tgt = "TF", "target"
    elif {"source", "target"} <= set(df.columns):
        src, tgt = "source", "target"
    else:
        raise ValueError(f"{trrust_edges_csv} must have TF,target or source,target columns")

    out = df[[src, tgt]].copy()
    out.columns = ["source", "target"]
    out["source"] = out["source"].astype(str)
    out["target"] = out["target"].astype(str)

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)


def load_edges(edges_csv: str) -> list[tuple[str, str]]:
    df = pd.read_csv(edges_csv)
    if not {"source", "target"} <= set(df.columns):
        raise ValueError(f"{edges_csv} must have columns source,target")
    return list(zip(df["source"].astype(str), df["target"].astype(str)))

