#!/usr/bin/env python3
"""
OT score concentration analysis for pd_prime_vs_baselines.csv (targets-only).

Key features:
- Filters out tiny clusters by default (min cluster size), to avoid singleton artifacts.
- Uses a hypergeometric test to quantify enrichment of "high OT" genes in each cluster.
- Produces per-cluster summaries and best cluster per method.

Usage:
  python ot_score_analysis.py pd_prime_vs_baselines.csv
  python ot_score_analysis.py pd_prime_vs_baselines.csv --top-pct 5 --min-cluster-size 15

Outputs:
  - ot_cluster_summary_targets.csv                     (eligible clusters only)
  - ot_cluster_best_per_method.csv                     (best eligible cluster per method)
  - ot_cluster_summary_targets_allclusters.csv         (all clusters, with eligibility flag)
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

try:
    from scipy.stats import hypergeom
except Exception as e:
    hypergeom = None


METHOD_COLUMNS = [
    ("baseline", "baseline_cluster"),
    ("prime_nonprime", "prime_cluster_nonprime"),
    ("prime_primecopy", "prime_cluster_primecopy"),  # NEW
    ("directedlap", "directedlap_cluster"),
    ("infomap", "infomap_cluster"),
]


def safe_mean(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean()) if len(x) else float("nan")


def safe_median(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.median()) if len(x) else float("nan")


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        q[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def hypergeom_p_value(N: int, K: int, n: int, k: int) -> float:
    """
    P(X >= k) where X ~ Hypergeom(N total, K successes in population, n draws).
    """
    if hypergeom is None:
        return float("nan")
    # survival function for >=k
    return float(hypergeom.sf(k - 1, N, K, n))


def analyze_ot_concentration(
    df: pd.DataFrame,
    top_pct: float = 10.0,
    min_cluster_size: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute per-cluster OT-score concentration summaries on TARGET-ONLY nodes.

    top_pct: define "high PD" genes as those in the top top_pct% of OT score among targets.
    min_cluster_size: clusters smaller than this are treated as ineligible for "best cluster" selection.

    Returns:
      eligible_summary, best_per_method, allclusters_summary
    """
    required = {"gene", "is_tf", "ot_score"} | {c for _, c in METHOD_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    targets = df[df["is_tf"] == 0].copy()
    targets["ot_score"] = pd.to_numeric(targets["ot_score"], errors="coerce")
    scored = targets.dropna(subset=["ot_score"]).copy()
    if len(scored) < 20:
        raise ValueError("Not enough target nodes with OT scores to analyze.")

    # Define threshold for high OT
    q = 1.0 - (top_pct / 100.0)
    thr = float(scored["ot_score"].quantile(q))
    scored["is_high_ot"] = scored["ot_score"] >= thr

    # Global rates for hypergeom
    N = int(len(scored))                      # total scored targets
    K = int(scored["is_high_ot"].sum())       # total "high OT" among targets
    overall_high_frac = K / N if N > 0 else float("nan")

    if K == 0:
        raise ValueError("No high-OT genes found under this threshold; try a larger top_pct.")

    rows = []
    for method_name, col in METHOD_COLUMNS:
        tmp = scored.dropna(subset=[col]).copy()
        # labels can be large; enforce int for grouping
        tmp[col] = tmp[col].astype(int)

        for cluster_id, g in tmp.groupby(col):
            n = int(len(g))
            k = int(g["is_high_ot"].sum())
            high_frac = (k / n) if n > 0 else float("nan")
            fold = (high_frac / overall_high_frac) if overall_high_frac > 0 else float("nan")
            pval = hypergeom_p_value(N=N, K=K, n=n, k=k)

            rows.append(
                {
                    "method": method_name,
                    "cluster": int(cluster_id),
                    "n_targets_scored": n,
                    "high_count": k,
                    "high_frac_top_pct": high_frac,
                    "high_fold_enrichment": fold,
                    "hypergeom_pval": pval,
                    "ot_mean": safe_mean(g["ot_score"]),
                    "ot_median": safe_median(g["ot_score"]),
                    "high_threshold": thr,
                    "overall_high_frac": overall_high_frac,
                    "eligible_min_cluster_size": int(n >= min_cluster_size),
                }
            )

    allclusters = pd.DataFrame(rows)

    # FDR within each method (optional but helpful)
    if hypergeom is not None and len(allclusters) > 0:
        allclusters["hypergeom_qval_method"] = np.nan
        for method in allclusters["method"].unique():
            msk = allclusters["method"] == method
            pvals = allclusters.loc[msk, "hypergeom_pval"].astype(float).values
            allclusters.loc[msk, "hypergeom_qval_method"] = bh_fdr(pvals)
    else:
        allclusters["hypergeom_qval_method"] = np.nan

    # Eligible set for selecting "best"
    eligible = allclusters[allclusters["eligible_min_cluster_size"] == 1].copy()

    # Rank clusters: (1) q-value / p-value, (2) fold, (3) mean OT, (4) size
    # If scipy isn't available, fall back to fold/mean/size.
    if hypergeom is not None:
        sort_cols = ["method", "hypergeom_qval_method", "high_fold_enrichment", "ot_mean", "n_targets_scored"]
        ascending = [True, True, False, False, False]
    else:
        sort_cols = ["method", "high_fold_enrichment", "ot_mean", "n_targets_scored"]
        ascending = [True, False, False, False]

    eligible_sorted = eligible.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

    best = (
        eligible_sorted.groupby("method", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    return eligible_sorted, best, allclusters.sort_values(["method", "high_fold_enrichment"], ascending=[True, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Path to pd_prime_vs_baselines.csv")
    ap.add_argument("--top-pct", type=float, default=10.0, help="Define 'high OT' as top X%% among targets (default 10)")
    ap.add_argument("--min-cluster-size", type=int, default=10, help="Minimum cluster size to be eligible (default 10)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    eligible, best, allclusters = analyze_ot_concentration(
        df,
        top_pct=args.top_pct,
        min_cluster_size=args.min_cluster_size,
    )

    out_all = "ot_cluster_summary_targets_allclusters.csv"
    out_eligible = "ot_cluster_summary_targets.csv"
    out_best = "ot_cluster_best_per_method.csv"

    allclusters.to_csv(out_all, index=False)
    eligible.to_csv(out_eligible, index=False)
    best.to_csv(out_best, index=False)

    print(f"\nHigh-OT definition: top {args.top_pct:.1f}% of OT scores among targets")
    print(f"Eligibility: clusters with n_targets_scored >= {args.min_cluster_size}")
    if hypergeom is None:
        print("Note: scipy not available; hypergeometric p-values/q-values are NaN.")

    print(f"\nSaved:\n  - {out_all}\n  - {out_eligible}\n  - {out_best}\n")

    if len(best) == 0:
        print("No eligible clusters found under current min-cluster-size; lower --min-cluster-size.")
        return

    print("Best PD-enriched *eligible* target cluster per method:")
    for _, r in best.iterrows():
        ptxt = ""
        if hypergeom is not None:
            ptxt = f"  p={r['hypergeom_pval']:.2e}  q={r['hypergeom_qval_method']:.2e}"
        print(
            f"  {r['method']:>14s}: cluster={int(r['cluster'])}"
            f"  n={int(r['n_targets_scored'])}"
            f"  high_frac={r['high_frac_top_pct']:.3f}"
            f"  fold={r['high_fold_enrichment']:.2f}"
            f"  ot_mean={r['ot_mean']:.3f}"
            f"  ot_median={r['ot_median']:.3f}"
            f"{ptxt}"
        )

    print("\nTop 3 eligible clusters per method:")
    for method in eligible["method"].unique():
        top3 = eligible[eligible["method"] == method].head(3)
        print(f"\n[{method}]")
        for _, r in top3.iterrows():
            ptxt = ""
            if hypergeom is not None:
                ptxt = f" p={r['hypergeom_pval']:.1e} q={r['hypergeom_qval_method']:.1e}"
            print(
                f"  cluster={int(r['cluster']):>3d}"
                f" n={int(r['n_targets_scored']):>4d}"
                f" high={int(r['high_count']):>3d}"
                f" frac={r['high_frac_top_pct']:.3f}"
                f" fold={r['high_fold_enrichment']:.2f}"
                f" mean={r['ot_mean']:.3f}"
                f"{ptxt}"
            )


if __name__ == "__main__":
    main()

