#!/usr/bin/env python3
"""
Experiment 3: Cross-disease transferability.

Compares cluster labels across diseases on the INTERSECTION of genes.

Inputs:
  - <prefix>_prime_vs_baselines.csv for each prefix (pd, ad, als)

Outputs:
  - cross_disease_results/tf_transfer_ari.csv
  - cross_disease_results/target_transfer_ari.csv
  - cross_disease_results/summary.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from itertools import combinations
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


METHOD_COLS = {
    "baseline": "baseline_cluster",
    "prime_nonprime": "prime_cluster_nonprime",
    "prime_primecopy": "prime_cluster_primecopy",
    "directedlap": "directedlap_cluster",
    "infomap": "infomap_cluster",
}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_labels(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["gene"] = df["gene"].astype(str).str.upper()
    df["is_tf"] = pd.to_numeric(df["is_tf"], errors="coerce").fillna(0).astype(int)
    # normalize cluster cols
    for _, col in METHOD_COLS.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ari_on_intersection(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    col: str,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> Tuple[float, int]:
    """
    Compute ARI between df_a[col] and df_b[col] on gene intersection within masked subsets.
    Returns (ari, n_overlap_used). If too small, returns (nan, n).
    """
    if col not in df_a.columns or col not in df_b.columns:
        return float("nan"), 0

    a = df_a.loc[mask_a, ["gene", col]].dropna()
    b = df_b.loc[mask_b, ["gene", col]].dropna()

    merged = a.merge(b, on="gene", how="inner", suffixes=("_a", "_b"))
    n = len(merged)
    if n < 10:
        return float("nan"), n

    la = merged[f"{col}_a"].astype(int).values
    lb = merged[f"{col}_b"].astype(int).values
    return float(adjusted_rand_score(la, lb)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", default="pd,ad,als", help="Comma-separated prefixes (default pd,ad,als)")
    ap.add_argument("--outdir", default="cross_disease_results", help="Output directory")
    args = ap.parse_args()

    prefixes = [p.strip() for p in args.prefixes.split(",") if p.strip()]
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    # Load all
    data: Dict[str, pd.DataFrame] = {}
    for p in prefixes:
        fn = f"{p}_prime_vs_baselines.csv"
        data[p] = load_labels(fn)

    tf_rows = []
    tgt_rows = []

    for (p1, p2) in combinations(prefixes, 2):
        df1, df2 = data[p1], data[p2]
        tf_mask1 = df1["is_tf"] == 1
        tf_mask2 = df2["is_tf"] == 1
        tgt_mask1 = df1["is_tf"] == 0
        tgt_mask2 = df2["is_tf"] == 0

        for method, col in METHOD_COLS.items():
            tf_ari, tf_n = ari_on_intersection(df1, df2, col, tf_mask1, tf_mask2)
            tgt_ari, tgt_n = ari_on_intersection(df1, df2, col, tgt_mask1, tgt_mask2)

            tf_rows.append({"pair": f"{p1}-{p2}", "method": method, "ari": tf_ari, "n_overlap": tf_n})
            tgt_rows.append({"pair": f"{p1}-{p2}", "method": method, "ari": tgt_ari, "n_overlap": tgt_n})

    tf_df = pd.DataFrame(tf_rows)
    tgt_df = pd.DataFrame(tgt_rows)

    tf_out = outdir / "tf_transfer_ari.csv"
    tgt_out = outdir / "target_transfer_ari.csv"
    tf_df.to_csv(tf_out, index=False)
    tgt_df.to_csv(tgt_out, index=False)

    # Human-readable summary
    lines = []
    lines.append("Cross-disease transferability (ARI on intersections)\n")

    def summarize(df: pd.DataFrame, title: str) -> None:
        lines.append(title)
        for method in df["method"].unique():
            sub = df[df["method"] == method].copy()
            vals = sub["ari"].dropna().values
            overlaps = sub.loc[sub["ari"].notna(), "n_overlap"].values
            if len(vals) == 0:
                lines.append(f"  {method:>14s}: (insufficient overlap)")
            else:
                lines.append(
                    f"  {method:>14s}: mean_ari={np.mean(vals):.3f} "
                    f"(min={np.min(vals):.3f}, max={np.max(vals):.3f}, n_pairs={len(vals)}) "
                    f"| mean_overlap={np.mean(overlaps):.1f}"
                )
        lines.append("")

    summarize(tf_df, "TF programs:")
    summarize(tgt_df, "Target programs:")

    # Also list per-pair results (useful for debugging)
    lines.append("Per-pair details (TF):")
    for _, r in tf_df.sort_values(["pair", "method"]).iterrows():
        lines.append(f"  {r['pair']:>7s}  {r['method']:<14s}  ari={r['ari']}  overlap={int(r['n_overlap'])}")
    lines.append("")
    lines.append("Per-pair details (Target):")
    for _, r in tgt_df.sort_values(["pair", "method"]).iterrows():
        lines.append(f"  {r['pair']:>7s}  {r['method']:<14s}  ari={r['ari']}  overlap={int(r['n_overlap'])}")

    summary_txt = outdir / "summary.txt"
    summary_txt.write_text("\n".join(lines))

    print(f"Saved:\n  {tf_out}\n  {tgt_out}\n  {summary_txt}")


if __name__ == "__main__":
    main()

