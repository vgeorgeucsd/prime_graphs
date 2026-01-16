#!/usr/bin/env python3
"""
OT score concentration analysis for pd_prime_vs_baselines.csv.

Usage:
  python ot_score_analysis.py pd_prime_vs_baselines.csv
  python ot_score_analysis.py pd_prime_vs_baselines.csv --top-pct 10

Outputs:
  - ot_cluster_summary_targets.csv
  - ot_cluster_best_per_method.csv
"""

from __future__ import annotations

import argparse
import math
import numpy as np
import pandas as pd


METHOD_COLUMNS = [
    ("baseline", "baseline_cluster"),
    ("prime_nonprime", "prime_cluster_nonprime"),
    ("directedlap", "directedlap_cluster"),
    ("infomap", "infomap_cluster"),
]


def safe_mean(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean()) if len(x) else float("nan")


def safe_median(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.median()) if len(x) else float("nan")


def analyze_ot_concentration(df: pd.DataFrame, top_pct: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute per-cluster OT-score concentration summaries on TARGET-ONLY nodes.

    top_pct: define "high PD" genes as those in the top top_pct% of OT score among targets.
    """
    required = {"gene", "is_tf", "ot_score"} | {c for _, c in METHOD_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    # Focus on targets only (non-TF) and with OT scores present
    targets = df[df["is_tf"] == 0].copy()
    targets["ot_score"] = pd.to_numeric(targets["ot_score"], errors="coerce")

    scored = targets.dropna(subset=["ot_score"]).copy()
    if len(scored) < 20:
        raise ValueError("Not enough target nodes with OT scores to analyze.")

    # Define high-score threshold among targets
    q = 1.0 - (top_pct / 100.0)
    thr = float(scored["ot_score"].quantile(q))
    scored["is_high_ot"] = scored["ot_score"] >= thr

    overall_high_frac = float(scored["is_high_ot"].mean())
    if overall_high_frac <= 0:
        raise ValueError("High-OT fraction is zero; check OT scores or top_pct.")

    rows = []
    for method_name, col in METHOD_COLUMNS:
        # Some labels may be missing; coerce to string-like groups
        tmp = scored.dropna(subset=[col]).copy()
        tmp[col] = tmp[col].astype(int)

        for cluster_id, g in tmp.groupby(col):
            n = int(len(g))
            high_frac = float(g["is_high_ot"].mean()) if n > 0 else float("nan")
            fold = (high_frac / overall_high_frac) if overall_high_frac > 0 else float("nan")

            rows.append(
                {
                    "method": method_name,
                    "cluster": int(cluster_id),
                    "n_targets_scored": n,
                    "ot_mean": safe_mean(g["ot_score"]),
                    "ot_median": safe_median(g["ot_score"]),
                    "high_frac_top_pct": high_frac,
                    "high_fold_enrichment": fold,
                    "high_count": int(g["is_high_ot"].sum()),
                    "high_threshold": thr,
                    "overall_high_frac": overall_high_frac,
                }
            )

    summary = pd.DataFrame(rows)

    # Best cluster per method: prioritize enrichment fold, break ties by mean OT and size
    best = (
        summary.sort_values(
            ["method", "high_fold_enrichment", "ot_mean", "n_targets_scored"],
            ascending=[True, False, False, False],
        )
        .groupby("method", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    return summary.sort_values(["method", "high_fold_enrichment"], ascending=[True, False]), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Path to pd_prime_vs_baselines.csv")
    ap.add_argument("--top-pct", type=float, default=10.0, help="Define 'high OT' as top X%% among targets (default 10)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    summary, best = analyze_ot_concentration(df, top_pct=args.top_pct)

    out1 = "ot_cluster_summary_targets.csv"
    out2 = "ot_cluster_best_per_method.csv"
    summary.to_csv(out1, index=False)
    best.to_csv(out2, index=False)

    # Print concise report
    print(f"\nHigh-OT definition: top {args.top_pct:.1f}% of OT scores among targets")
    print(f"Saved:\n  - {out1}\n  - {out2}\n")

    print("Best PD-enriched target cluster per method:")
    for _, r in best.iterrows():
        print(
            f"  {r['method']:>14s}: cluster={int(r['cluster'])}"
            f"  n={int(r['n_targets_scored'])}"
            f"  high_frac={r['high_frac_top_pct']:.3f}"
            f"  fold={r['high_fold_enrichment']:.2f}"
            f"  ot_mean={r['ot_mean']:.3f}"
            f"  ot_median={r['ot_median']:.3f}"
        )

    # Optional: show top 3 clusters per method
    print("\nTop 3 clusters per method by enrichment fold:")
    for method in summary["method"].unique():
        top3 = summary[summary["method"] == method].head(3)
        print(f"\n[{method}]")
        for _, r in top3.iterrows():
            print(
                f"  cluster={int(r['cluster']):>3d}"
                f"  n={int(r['n_targets_scored']):>4d}"
                f"  high_frac={r['high_frac_top_pct']:.3f}"
                f"  fold={r['high_fold_enrichment']:.2f}"
                f"  mean={r['ot_mean']:.3f}"
            )


if __name__ == "__main__":
    main()

