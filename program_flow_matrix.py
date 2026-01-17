#!/usr/bin/env python3
"""
Experiment 1: Program-to-program flow matrices.

Inputs:
  - pd_prime_vs_baselines.csv          (node labels, cluster assignments, is_tf)
  - pd_trrust_filtered_edges.csv       (TF,target edges used in the run)

Outputs (written to ./program_flow_results/):
  - flow_<method>.csv                  (raw counts matrix)
  - flow_<method>_rownorm.csv          (row-normalized: TF-program -> distribution over target-programs)
  - flow_<method>_top_edges.csv        (top TF-program -> target-program pairs by count)
  - summary.csv                        (quick scalar summaries per method)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd


METHODS = {
    # method_name: (tf_cluster_col, target_cluster_col)
    "prime_role_split": ("prime_cluster_nonprime", "prime_cluster_primecopy"),
    "baseline": ("baseline_cluster", "baseline_cluster"),
    "directedlap": ("directedlap_cluster", "directedlap_cluster"),
    "infomap": ("infomap_cluster", "infomap_cluster"),
}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_labels(labels_csv: str) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    required = {"gene", "is_tf"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"labels file missing columns: {sorted(missing)}")
    return df


def load_edges(edges_csv: str) -> pd.DataFrame:
    e = pd.read_csv(edges_csv)
    required = {"TF", "target"}
    missing = required - set(e.columns)
    if missing:
        raise ValueError(f"edges file missing columns: {sorted(missing)}")
    e["TF"] = e["TF"].astype(str).str.upper()
    e["target"] = e["target"].astype(str).str.upper()
    return e.dropna().drop_duplicates()


def build_cluster_maps(df: pd.DataFrame, col: str) -> Dict[str, int]:
    """
    gene -> cluster_id mapping (int).
    """
    if col not in df.columns:
        raise ValueError(f"labels missing cluster column: {col}")
    tmp = df[["gene", col]].copy()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
    tmp = tmp.dropna(subset=[col])
    tmp[col] = tmp[col].astype(int)
    return dict(zip(tmp["gene"].astype(str).str.upper(), tmp[col]))


def flow_matrix(
    edges: pd.DataFrame,
    tf_map: Dict[str, int],
    tgt_map: Dict[str, int],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      counts_df: TF_cluster x target_cluster counts
      rownorm_df: row-normalized (each TF cluster sums to 1 if it has any edges)
    """
    pairs = []
    for tf, tgt in zip(edges["TF"], edges["target"]):
        if tf in tf_map and tgt in tgt_map:
            pairs.append((tf_map[tf], tgt_map[tgt]))

    if not pairs:
        raise ValueError("No edges mapped to clusters (check label coverage).")

    pairs = np.array(pairs, dtype=int)
    tf_ids = pairs[:, 0]
    tgt_ids = pairs[:, 1]

    tf_clusters = np.unique(tf_ids)
    tgt_clusters = np.unique(tgt_ids)

    # Build dense matrix on observed cluster IDs
    tf_index = {c: i for i, c in enumerate(sorted(tf_clusters))}
    tgt_index = {c: j for j, c in enumerate(sorted(tgt_clusters))}

    M = np.zeros((len(tf_index), len(tgt_index)), dtype=int)
    for a, b in pairs:
        M[tf_index[a], tgt_index[b]] += 1

    counts_df = pd.DataFrame(
        M,
        index=[f"TFc{c}" for c in sorted(tf_clusters)],
        columns=[f"Tc{c}" for c in sorted(tgt_clusters)],
    )

    # Row-normalized
    row_sums = counts_df.sum(axis=1).replace(0, np.nan)
    rownorm_df = counts_df.div(row_sums, axis=0).fillna(0.0)

    return counts_df, rownorm_df


def top_pairs(counts_df: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    rows = []
    for i in counts_df.index:
        for j in counts_df.columns:
            v = int(counts_df.loc[i, j])
            if v > 0:
                rows.append((i, j, v))
    out = pd.DataFrame(rows, columns=["TF_program", "Target_program", "edge_count"])
    return out.sort_values("edge_count", ascending=False).head(top_n).reset_index(drop=True)


def concentration_metrics(rownorm_df: pd.DataFrame) -> Tuple[float, float]:
    """
    Returns:
      mean_top1: average max outgoing fraction per TF program
      mean_entropy: average Shannon entropy of outgoing distribution per TF program
    """
    P = rownorm_df.values.astype(float)
    if P.size == 0:
        return float("nan"), float("nan")

    # mean top-1 mass
    mean_top1 = float(np.mean(np.max(P, axis=1)))

    # entropy per row (natural log), ignoring zeros
    eps = 1e-12
    P_clip = np.clip(P, eps, 1.0)
    ent = -np.sum(P_clip * np.log(P_clip), axis=1)
    mean_ent = float(np.mean(ent))

    return mean_top1, mean_ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="pd_prime_vs_baselines.csv", help="Labels CSV from run_compare.py")
    ap.add_argument("--edges", default="pd_trrust_filtered_edges.csv", help="Edge list saved by run_compare.py --save-edges")
    ap.add_argument("--outdir", default="program_flow_results", help="Output directory")
    ap.add_argument("--top-n", type=int, default=25, help="Top program pairs to list")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    labels = load_labels(args.labels)
    edges = load_edges(args.edges)

    # sanity: ensure TF/target classification exists
    labels["gene"] = labels["gene"].astype(str).str.upper()
    labels["is_tf"] = pd.to_numeric(labels["is_tf"], errors="coerce").fillna(0).astype(int)

    # Make TF-only and target-only subsets for mapping (prevents accidental mapping of wrong side)
    labels_tf = labels[labels["is_tf"] == 1].copy()
    labels_tgt = labels[labels["is_tf"] == 0].copy()

    summaries = []

    for method, (tf_col, tgt_col) in METHODS.items():
        print(f"\n[{method}] building flow matrix using TF={tf_col} -> Target={tgt_col}")

        tf_map = build_cluster_maps(labels_tf, tf_col)
        tgt_map = build_cluster_maps(labels_tgt, tgt_col)

        counts_df, rownorm_df = flow_matrix(edges, tf_map=tf_map, tgt_map=tgt_map)

        counts_path = outdir / f"flow_{method}.csv"
        rownorm_path = outdir / f"flow_{method}_rownorm.csv"
        counts_df.to_csv(counts_path)
        rownorm_df.to_csv(rownorm_path)

        top_df = top_pairs(counts_df, top_n=args.top_n)
        top_path = outdir / f"flow_{method}_top_edges.csv"
        top_df.to_csv(top_path, index=False)

        mean_top1, mean_ent = concentration_metrics(rownorm_df)

        summaries.append(
            {
                "method": method,
                "n_tf_programs": counts_df.shape[0],
                "n_target_programs": counts_df.shape[1],
                "total_edges_mapped": int(counts_df.values.sum()),
                "mean_top1_mass": mean_top1,
                "mean_row_entropy": mean_ent,
                "top_pair": (top_df.iloc[0]["TF_program"] + "->" + top_df.iloc[0]["Target_program"]) if len(top_df) else None,
                "top_pair_edges": int(top_df.iloc[0]["edge_count"]) if len(top_df) else 0,
            }
        )

        print(f"  saved: {counts_path}")
        print(f"  saved: {rownorm_path}")
        print(f"  saved: {top_path}")

    summary_df = pd.DataFrame(summaries).sort_values("mean_top1_mass", ascending=False)
    summary_out = outdir / "summary.csv"
    summary_df.to_csv(summary_out, index=False)
    print(f"\nSaved summary: {summary_out}")
    print("Interpretation tip: higher mean_top1_mass = TF programs map to fewer target programs (more modular/control-like).")


if __name__ == "__main__":
    main()

