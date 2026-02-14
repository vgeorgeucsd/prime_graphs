#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="*_prime_vs_baselines.csv (node as first col)")
    ap.add_argument("--edges", required=True, help="*_filtered_edges.csv with source,target")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[2]
    prog = repo / "prime_graphs" / "program_flow_matrix.py"

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # --- Adapt edges: source,target -> TF,target (only for this wrapper) ---
    e = pd.read_csv(args.edges)
    if not {"source", "target"} <= set(e.columns):
        raise ValueError(f"{args.edges} needs source,target; got {list(e.columns)}")
    e2 = e.rename(columns={"source": "TF"})[["TF", "target"]].drop_duplicates()
    edges_tmp = outdir / "edges_for_flow.csv"
    e2.to_csv(edges_tmp, index=False)

    # --- Adapt labels: ensure 'gene' exists if program_flow expects it ---
    L = pd.read_csv(args.labels)
    if "node" not in L.columns:
        raise ValueError(f"{args.labels} needs node column; got {list(L.columns)}")
    L2 = L.copy()
    if "gene" not in L2.columns:
        L2["gene"] = L2["node"]
    # --- Build is_tf from edges: nodes that appear as sources ---
    sources = set(e["source"].astype(str))
    L2["is_tf"] = L2["node"].astype(str).isin(sources).astype(int)

    labels_tmp = outdir / (Path(args.labels).stem + "_for_flow.csv")
    L2.to_csv(labels_tmp, index=False)

    cmd = [
        "python", str(prog),
        "--labels", str(labels_tmp),
        "--edges", str(edges_tmp),
        "--outdir", str(outdir),
    ]
    print("[RUN]", " ".join(cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()

