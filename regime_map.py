#!/usr/bin/env python3
"""
Regime map: relate graph structure to method advantage.

Computes, for each disease pair:
  - density_d1 = edges/nodes for disease 1
  - density_d2 = edges/nodes for disease 2
  - mean_density = (density_d1 + density_d2)/2
  - delta_ari = ARI(prime_nonprime) - ARI(baseline)

Outputs:
  <outdir>/regime_map_pairs.csv
  <outdir>/regime_map_scatter.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def disease_stats(prefix: str) -> dict:
    L = pd.read_csv(f"{prefix}_prime_vs_baselines.csv")
    E = pd.read_csv(f"{prefix}_trrust_filtered_edges.csv")
    n_nodes = int(L["gene"].nunique())
    n_edges = int(len(E.drop_duplicates()))
    density = float(n_edges) / float(n_nodes) if n_nodes > 0 else float("nan")
    return {"prefix": prefix, "n_nodes": n_nodes, "n_edges": n_edges, "density": density}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf_csv", default="cross_disease_results_7/tf_transfer_ari.csv")
    ap.add_argument("--outdir", default="figs")
    ap.add_argument("--prime_method", default="prime_nonprime")
    ap.add_argument("--baseline_method", default="baseline")
    ap.add_argument("--prefixes", default="pd,ad,als,hd,ms,epilepsy,scz")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    prefixes = [p.strip() for p in args.prefixes.split(",") if p.strip()]
    stats = {p: disease_stats(p) for p in prefixes}

    df = pd.read_csv(args.tf_csv)
    df["ari"] = pd.to_numeric(df["ari"], errors="coerce")

    prime = df[df["method"] == args.prime_method][["pair", "ari"]].rename(columns={"ari": "ari_prime"})
    base = df[df["method"] == args.baseline_method][["pair", "ari"]].rename(columns={"ari": "ari_base"})
    merged = prime.merge(base, on="pair", how="inner").dropna(subset=["ari_prime", "ari_base"])

    rows = []
    for _, r in merged.iterrows():
        pair = r["pair"]
        a, b = pair.split("-")
        if a not in stats or b not in stats:
            continue
        rows.append({
            "pair": pair,
            "d1": a, "d2": b,
            "density_d1": stats[a]["density"],
            "density_d2": stats[b]["density"],
            "mean_density": 0.5 * (stats[a]["density"] + stats[b]["density"]),
            "delta_ari": float(r["ari_prime"] - r["ari_base"]),
            "ari_prime": float(r["ari_prime"]),
            "ari_base": float(r["ari_base"]),
            "n_overlap": int(df[(df["pair"] == pair) & (df["method"] == args.prime_method)]["n_overlap"].values[0]),
        })

    out = pd.DataFrame(rows)
    out_csv = outdir / "regime_map_pairs.csv"
    out.to_csv(out_csv, index=False)

    # Scatter plot
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    ax.scatter(out["mean_density"], out["delta_ari"])
    ax.axhline(0.0)
    ax.set_xlabel("Mean graph density (edges/nodes)")
    ax.set_ylabel(f"ΔARI = {args.prime_method} − {args.baseline_method}")
    ax.set_title("Regime map: where does prime help?")
    plt.tight_layout()
    out_png = outdir / "regime_map_scatter.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    print(f"Saved: {out_csv}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()

