#!/usr/bin/env python3
"""
Experiment 1: Program flow matrices TF_program -> Target_program.

Adds hub-normalized version:
- Each TF->target edge contributes weight = 1/outdegree(TF) in addition to raw count.
This reduces “single TF hub dominates everything” artifacts.

Outputs per method:
  flow_<method>.csv
  flow_<method>_rownorm.csv
  flow_<method>_top_edges.csv
  flow_<method>_hubnorm.csv
  flow_<method>_hubnorm_rownorm.csv
  flow_<method>_hubnorm_top_edges.csv

And summary.csv with both raw and hub-normalized metrics.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


METHODS = [
    ("prime_role_split", "prime_cluster_nonprime", "prime_cluster_primecopy"),
    ("baseline", "baseline_cluster", "baseline_cluster"),
    ("directedlap", "directedlap_cluster", "directedlap_cluster"),
    ("infomap", "infomap_cluster", "infomap_cluster"),
]


def load_labels(labels_csv: str) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    for c in ["gene", "is_tf"]:
        if c not in df.columns:
            raise RuntimeError(f"{labels_csv}: missing column '{c}'")
    return df


def load_edges(edges_csv: str) -> pd.DataFrame:
    """
    Expected columns: TF, target
    (If your edge list uses different headers, update here.)
    """
    df = pd.read_csv(edges_csv)
    if "TF" not in df.columns or "target" not in df.columns:
        raise RuntimeError(f"{edges_csv}: expected columns TF,target; got {list(df.columns)}")
    df = df[["TF", "target"]].copy()
    return df


def row_normalize(M: pd.DataFrame) -> pd.DataFrame:
    denom = M.sum(axis=1).replace(0, np.nan)
    return M.div(denom, axis=0).fillna(0.0)


def row_entropy(P: pd.DataFrame, eps: float = 1e-12) -> pd.Series:
    A = P.values
    A = np.clip(A, eps, 1.0)
    H = -(A * np.log(A)).sum(axis=1)
    # If a row was all zeros pre-normalization, row_normalize makes it all zeros; entropy should be 0
    zero_rows = (P.sum(axis=1) == 0).values
    H[zero_rows] = 0.0
    return pd.Series(H, index=P.index)


def top1_mass(P: pd.DataFrame) -> pd.Series:
    return P.max(axis=1)


def top_edges(M: pd.DataFrame, topn: int = 50) -> pd.DataFrame:
    stacked = M.stack().reset_index()
    stacked.columns = ["TF_program", "Target_program", "edge_count"]
    stacked = stacked.sort_values("edge_count", ascending=False)
    stacked = stacked[stacked["edge_count"] > 0]
    return stacked.head(topn)


def build_flow_matrix(
    labels: pd.DataFrame,
    edges: pd.DataFrame,
    tf_col: str,
    tgt_col: str,
    hubnorm: bool = False,
) -> pd.DataFrame:
    """
    Build TF_program -> Target_program flow matrix.
    hubnorm: weight each edge by 1/outdegree(TF) instead of 1.
    """
    # Map gene -> program id
    g2tfprog = labels.set_index("gene")[tf_col].to_dict()
    g2tgtprog = labels.set_index("gene")[tgt_col].to_dict()

    # TF outdegree for hub normalization
    outdeg = edges["TF"].value_counts().to_dict()

    # Determine all program labels seen among edges (only nodes that appear in edges)
    tf_progs = sorted({g2tfprog.get(tf) for tf in edges["TF"] if tf in g2tfprog})
    tgt_progs = sorted({g2tgtprog.get(t) for t in edges["target"] if t in g2tgtprog})

    tf_progs = [p for p in tf_progs if p is not None]
    tgt_progs = [p for p in tgt_progs if p is not None]

    # Canonical program names
    tf_names = [f"TFc{int(p)}" for p in tf_progs]
    tgt_names = [f"Tc{int(p)}" for p in tgt_progs]

    tf_idx = {p: i for i, p in enumerate(tf_progs)}
    tgt_idx = {p: i for i, p in enumerate(tgt_progs)}

    M = np.zeros((len(tf_progs), len(tgt_progs)), dtype=float)

    for _, r in edges.iterrows():
        tf = r["TF"]
        tgt = r["target"]
        if tf not in g2tfprog or tgt not in g2tgtprog:
            continue
        p_tf = g2tfprog.get(tf)
        p_tgt = g2tgtprog.get(tgt)
        if p_tf is None or p_tgt is None:
            continue
        if p_tf not in tf_idx or p_tgt not in tgt_idx:
            continue

        w = 1.0
        if hubnorm:
            d = outdeg.get(tf, 0)
            if d > 0:
                w = 1.0 / float(d)
            else:
                w = 0.0
        M[tf_idx[p_tf], tgt_idx[p_tgt]] += w

    dfM = pd.DataFrame(M, index=tf_names, columns=tgt_names)
    return dfM


def summarize_flow(method: str, M: pd.DataFrame) -> dict:
    P = row_normalize(M)
    t1 = top1_mass(P)
    H = row_entropy(P)

    # Most dominant pair (raw counts)
    te = top_edges(M, topn=1)
    if len(te) == 0:
        top_pair = ""
        top_pair_edges = 0.0
    else:
        top_pair = f"{te.iloc[0]['TF_program']}->{te.iloc[0]['Target_program']}"
        top_pair_edges = float(te.iloc[0]["edge_count"])

    return {
        "method": method,
        "n_tf_programs": int(M.shape[0]),
        "n_target_programs": int(M.shape[1]),
        "total_edges_mapped": float(M.values.sum()),
        "mean_top1_mass": float(t1.mean()) if len(t1) else 0.0,
        "mean_row_entropy": float(H.mean()) if len(H) else 0.0,
        "top_pair": top_pair,
        "top_pair_edges": top_pair_edges,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="pd_prime_vs_baselines.csv")
    ap.add_argument("--edges", default="pd_trrust_filtered_edges.csv")
    ap.add_argument("--outdir", default="program_flow_results")
    ap.add_argument("--top-edges", type=int, default=50)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(args.labels)
    edges = load_edges(args.edges)

    summaries = []

    for method, tf_col, tgt_col in METHODS:
        if tf_col not in labels.columns or tgt_col not in labels.columns:
            raise RuntimeError(f"{args.labels}: missing {tf_col} or {tgt_col} required for method {method}")

        # Raw flow
        M = build_flow_matrix(labels, edges, tf_col=tf_col, tgt_col=tgt_col, hubnorm=False)
        P = row_normalize(M)
        te = top_edges(M, topn=args.top_edges)

        # Hub-normalized flow
        Mh = build_flow_matrix(labels, edges, tf_col=tf_col, tgt_col=tgt_col, hubnorm=True)
        Ph = row_normalize(Mh)
        teh = top_edges(Mh, topn=args.top_edges)

        # Save
        M.to_csv(outdir / f"flow_{method}.csv")
        P.to_csv(outdir / f"flow_{method}_rownorm.csv")
        te.to_csv(outdir / f"flow_{method}_top_edges.csv", index=False)

        Mh.to_csv(outdir / f"flow_{method}_hubnorm.csv")
        Ph.to_csv(outdir / f"flow_{method}_hubnorm_rownorm.csv")
        teh.to_csv(outdir / f"flow_{method}_hubnorm_top_edges.csv", index=False)

        # Summaries
        s_raw = summarize_flow(method, M)
        s_hub = summarize_flow(method, Mh)

        # Attach hubnorm metrics with distinct keys
        s_raw.update({
            "hubnorm_mean_top1_mass": s_hub["mean_top1_mass"],
            "hubnorm_mean_row_entropy": s_hub["mean_row_entropy"],
            "hubnorm_top_pair": s_hub["top_pair"],
            "hubnorm_top_pair_edges": s_hub["top_pair_edges"],
        })
        summaries.append(s_raw)

        print(f"\n[{method}] building flow matrix using TF={tf_col} -> Target={tgt_col}")
        print(f"  saved: {outdir}/flow_{method}.csv")
        print(f"  saved: {outdir}/flow_{method}_rownorm.csv")
        print(f"  saved: {outdir}/flow_{method}_top_edges.csv")
        print(f"  saved: {outdir}/flow_{method}_hubnorm.csv")
        print(f"  saved: {outdir}/flow_{method}_hubnorm_rownorm.csv")
        print(f"  saved: {outdir}/flow_{method}_hubnorm_top_edges.csv")

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(outdir / "summary.csv", index=False)
    print(f"\nSaved summary: {outdir}/summary.csv")
    print("Interpretation tip: compare mean_top1_mass vs hubnorm_mean_top1_mass to detect hub-dominated artifacts.")


if __name__ == "__main__":
    main()

