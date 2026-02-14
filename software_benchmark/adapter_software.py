# prime_graphs/software_benchmark/adapter_software.py
from __future__ import annotations
from pathlib import Path
import pandas as pd


def load_edges(edges_csv: str) -> list[tuple[str, str]]:
    df = pd.read_csv(edges_csv)
    if not {"source", "target"} <= set(df.columns):
        raise ValueError(f"{edges_csv} must have columns source,target")
    return list(zip(df["source"].astype(str), df["target"].astype(str)))


def save_edges(edges: list[tuple[str, str]], out_csv: str) -> None:
    out = pd.DataFrame(edges, columns=["source", "target"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

