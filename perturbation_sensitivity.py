#!/usr/bin/env python3
"""
Experiment 2: TF-program perturbation sensitivity.

Inputs:
  - pd_prime_vs_baselines.csv
  - pd_trrust_filtered_edges.csv

Outputs -> ./perturb_results/
  - perturb_<method>_matrix_counts_baseline.csv
  - perturb_<method>_matrix_counts_post.csv
  - perturb_<method>_matrix_frac_loss.csv
  - perturb_<method>_tf_programs.csv
  - perturb_<method>_target_programs.csv
  - summary.csv

Interpretation:
- Higher impacted target-program count (at a given threshold) means TF programs exert more
  program-specific control (or the partition is sharper).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd


METHODS = {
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
    df["gene"] = df["gene"].astype(str).str.upper()
    df["is_tf"] = pd.to_numeric(df["is_tf"], errors="coerce").fillna(0).astype(int)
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


def build_cluster_map(df: pd.DataFrame, col: str) -> Dict[str, int]:
    if col not in df.columns:
        raise ValueError(f"labels missing cluster column: {col}")
    tmp = df[["gene", col]].copy()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
    tmp = tmp.dropna(subset=[col])
    tmp[col] = tmp[col].astype(int)
    return dict(zip(tmp["gene"], tmp[col]))


def build_flow_counts(
    edges: pd.DataFrame,
    tf_map: Dict[str, int],
    tgt_map: Dict[str, int],
) -> Tuple[np.ndarray, List[int], List[int]]:
    """
    Build TFcluster x TGTcluster counts matrix.
    Returns:
      M: counts matrix
      tf_ids_sorted: cluster ids corresponding to rows
      tgt_ids_sorted: cluster ids corresponding to cols
    """
    pairs = []
    for tf, tgt in zip(edges["TF"], edges["target"]):
        if tf in tf_map and tgt in tgt_map:
            pairs.append((tf_map[tf], tgt_map[tgt]))
    if not pairs:
        raise ValueError("No edges mapped to clusters.")

    pairs = np.asarray(pairs, dtype=int)
    tf_ids = sorted(np.unique(pairs[:, 0]).tolist())
    tgt_ids = sorted(np.unique(pairs[:, 1]).tolist())

    tf_index = {c: i for i, c in enumerate(tf_ids)}
    tgt_index = {c: j for j, c in enumerate(tgt_ids)}

    M = np.zeros((len(tf_ids), len(tgt_ids)), dtype=int)
    for a, b in pairs:
        M[tf_index[a], tgt_index[b]] += 1
    return M, tf_ids, tgt_ids


def frac_loss_matrix(M: np.ndarray) -> np.ndarray:
    """
    For each TF-program knockout i:
      baseline inputs to target-program j is sum_k M[k,j]
      after knockout: baseline - M[i,j]
      fractional loss = M[i,j] / baseline_inputs(j)
    Returns matrix (TF_program x target_program)
    """
    baseline_in = M.sum(axis=0).astype(float)  # per target-program incoming edges
    baseline_in[baseline_in == 0] = np.nan
    frac = M / baseline_in[None, :]
    frac = np.nan_to_num(frac, nan=0.0)
    return frac


def summarize_tf_programs(frac: np.ndarray, tf_ids: List[int], tgt_ids: List[int], thresholds: List[float]) -> pd.DataFrame:
    rows = []
    for i, tfc in enumerate(tf_ids):
        row = {"TF_program": f"TFc{tfc}"}
        for thr in thresholds:
            impacted = int(np.sum(frac[i, :] >= thr))
            row[f"n_targets_loss_ge_{thr:g}"] = impacted
        row["max_frac_loss"] = float(np.max(frac[i, :])) if frac.shape[1] else 0.0
        row["mean_frac_loss"] = float(np.mean(frac[i, :])) if frac.shape[1] else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_target_programs(frac: np.ndarray, tf_ids: List[int], tgt_ids: List[int], thresholds: List[float]) -> pd.DataFrame:
    rows = []
    # column-wise: for each target program, how many TF programs would cause >=thr loss
    for j, tc in enumerate(tgt_ids):
        col = frac[:, j]
        row = {"Target_program": f"Tc{tc}"}
        for thr in thresholds:
            vulnerable = int(np.sum(col >= thr))
            row[f"n_tf_loss_ge_{thr:g}"] = vulnerable
        row["max_frac_loss"] = float(np.max(col)) if frac.shape[0] else 0.0
        row["mean_frac_loss"] = float(np.mean(col)) if frac.shape[0] else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="pd_prime_vs_baselines.csv", help="Labels CSV")
    ap.add_argument("--edges", default="pd_trrust_filtered_edges.csv", help="Filtered edge list CSV")
    ap.add_argument("--outdir", default="perturb_results", help="Output directory")
    ap.add_argument("--thresholds", default="0.1,0.25,0.5", help="Comma-separated frac-loss thresholds")
    args = ap.parse_args()

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    labels = load_labels(args.labels)
    edges = load_edges(args.edges)

    labels_tf = labels[labels["is_tf"] == 1].copy()
    labels_tgt = labels[labels["is_tf"] == 0].copy()

    summaries = []

    for method, (tf_col, tgt_col) in METHODS.items():
        print(f"\n[{method}] TF={tf_col} -> Target={tgt_col}")

        tf_map = build_cluster_map(labels_tf, tf_col)
        tgt_map = build_cluster_map(labels_tgt, tgt_col)

        M, tf_ids, tgt_ids = build_flow_counts(edges, tf_map, tgt_map)
        frac = frac_loss_matrix(M)

        # Save matrices
        M_df = pd.DataFrame(M, index=[f"TFc{x}" for x in tf_ids], columns=[f"Tc{x}" for x in tgt_ids])
        frac_df = pd.DataFrame(frac, index=[f"TFc{x}" for x in tf_ids], columns=[f"Tc{x}" for x in tgt_ids])

        M_path = outdir / f"perturb_{method}_matrix_counts_baseline.csv"
        frac_path = outdir / f"perturb_{method}_matrix_frac_loss.csv"
        M_df.to_csv(M_path)
        frac_df.to_csv(frac_path)

        # Summaries
        tf_sum = summarize_tf_programs(frac, tf_ids, tgt_ids, thresholds)
        tgt_sum = summarize_target_programs(frac, tf_ids, tgt_ids, thresholds)

        tf_sum_path = outdir / f"perturb_{method}_tf_programs.csv"
        tgt_sum_path = outdir / f"perturb_{method}_target_programs.csv"
        tf_sum.to_csv(tf_sum_path, index=False)
        tgt_sum.to_csv(tgt_sum_path, index=False)

        # Method-level summary stats
        summaries.append(
            {
                "method": method,
                "n_tf_programs": len(tf_ids),
                "n_target_programs": len(tgt_ids),
                "edges_mapped": int(M.sum()),
                "mean_max_frac_loss_per_tf": float(tf_sum["max_frac_loss"].mean()) if len(tf_sum) else float("nan"),
                "mean_mean_frac_loss_per_tf": float(tf_sum["mean_frac_loss"].mean()) if len(tf_sum) else float("nan"),
                "overall_max_frac_loss": float(frac.max()) if frac.size else 0.0,
                # how many (tf,target) pairs exceed thresholds:
                **{f"pairs_ge_{thr:g}": int(np.sum(frac >= thr)) for thr in thresholds},
            }
        )

        print(f"  saved: {M_path}")
        print(f"  saved: {frac_path}")
        print(f"  saved: {tf_sum_path}")
        print(f"  saved: {tgt_sum_path}")

    summary_df = pd.DataFrame(summaries).sort_values("mean_max_frac_loss_per_tf", ascending=False)
    summary_out = outdir / "summary.csv"
    summary_df.to_csv(summary_out, index=False)
    print(f"\nSaved summary: {summary_out}")
    print("Interpretation tip: higher max/mean frac loss per TF program = stronger, more localized control.")


if __name__ == "__main__":
    main()

