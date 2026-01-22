#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import pandas as pd


DEFAULT_DISEASES = {
    "pd": "MONDO_0005180",
    "ad": "MONDO_0004975",
    "als": "MONDO_0004976",
}

EXTRA_DISEASES = {
    "hd": "MONDO_0007739",      # Huntington disease :contentReference[oaicite:4]{index=4}
    "ms": "MONDO_0005301",      # multiple sclerosis :contentReference[oaicite:5]{index=5}
    "epilepsy": "MONDO_0005027",# epilepsy :contentReference[oaicite:6]{index=6}
    "scz": "MONDO_0005090",     # schizophrenia :contentReference[oaicite:7]{index=7}
}


def sh(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd))
    subprocess.check_call(cmd)


def load_graph_stats(prefix: str) -> dict:
    # from <prefix>_trrust_filtered_edges.csv and <prefix>_prime_vs_baselines.csv
    edges = pd.read_csv(f"{prefix}_trrust_filtered_edges.csv")
    labels = pd.read_csv(f"{prefix}_prime_vs_baselines.csv")

    n_edges = len(edges.drop_duplicates())
    n_nodes = labels["gene"].nunique()
    n_tfs = int((labels["is_tf"] == 1).sum())
    n_targets = int((labels["is_tf"] == 0).sum())

    # infomap module count (on all nodes)
    if "infomap_cluster" in labels.columns:
        infomap_modules = int(labels["infomap_cluster"].nunique())
    else:
        infomap_modules = None

    return {
        "prefix": prefix,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_tfs": n_tfs,
        "n_targets": n_targets,
        "infomap_modules": infomap_modules,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-extra", action="store_true", help="Also run HD/MS/epilepsy/schizophrenia")
    ap.add_argument("--top", type=int, default=400, help="Top-N OpenTargets genes per disease")
    ap.add_argument("--k-cap", type=int, default=30, help="K cap for spectral methods")
    ap.add_argument("--alpha", type=float, default=0.85, help="Directed Laplacian alpha")
    ap.add_argument("--seed", type=int, default=7, help="Random seed")
    ap.add_argument("--force-refresh", action="store_true", help="Force refresh downloads/caches")
    ap.add_argument("--report-out", default="combined_report.csv", help="Output combined report CSV")
    args = ap.parse_args()

    diseases = dict(DEFAULT_DISEASES)
    if args.include_extra:
        diseases.update(EXTRA_DISEASES)

    prefixes = list(diseases.keys())

    # 1) Run per-disease pipeline
    for prefix, mondo in diseases.items():
        cmd = [
            "python", "run_compare.py",
            "--disease-id", mondo,
            "--out-prefix", prefix,
            "--top", str(args.top),
            "--k-cap", str(args.k_cap),
            "--alpha", str(args.alpha),
            "--seed", str(args.seed),
            "--save-edges",
        ]
        if args.force_refresh:
            cmd.append("--force-refresh")
        sh(cmd)

        # Experiment 1 for that disease: run in a dedicated folder (so outputs don’t overwrite)
        out1 = f"program_flow_results_{prefix}"
        sh(["python", "program_flow_matrix.py",
            "--labels", f"{prefix}_prime_vs_baselines.csv",
            "--edges", f"{prefix}_trrust_filtered_edges.csv",
            "--outdir", out1])

        # Experiment 2 for that disease
        out2 = f"perturb_results_{prefix}"
        sh(["python", "perturbation_sensitivity.py",
            "--labels", f"{prefix}_prime_vs_baselines.csv",
            "--edges", f"{prefix}_trrust_filtered_edges.csv",
            "--outdir", out2])

    # 2) Cross-disease transferability
    sh(["python", "cross_disease_transfer.py", "--prefixes", ",".join(prefixes), "--outdir", "cross_disease_results"])

    # 3) Build combined report
    rows = []
    for prefix in prefixes:
        stats = load_graph_stats(prefix)

        exp1 = pd.read_csv(f"program_flow_results_{prefix}/summary.csv")
        exp2 = pd.read_csv(f"perturb_results_{prefix}/summary.csv")

        # Merge method summaries into one row per (disease, method)
        for _, r1 in exp1.iterrows():
            method = r1["method"]
            r2 = exp2[exp2["method"] == method]
            r2d = r2.iloc[0].to_dict() if len(r2) else {}

            row = {
                **stats,
                "method": method,
                # Experiment 1 metrics
                "flow_mean_top1_mass": r1.get("mean_top1_mass"),
                "flow_mean_row_entropy": r1.get("mean_row_entropy"),
                "flow_top_pair": r1.get("top_pair"),
                "flow_top_pair_edges": r1.get("top_pair_edges"),
                # Experiment 2 metrics
                "pert_mean_max_frac_loss_per_tf": r2d.get("mean_max_frac_loss_per_tf"),
                "pert_mean_mean_frac_loss_per_tf": r2d.get("mean_mean_frac_loss_per_tf"),
                "pert_overall_max_frac_loss": r2d.get("overall_max_frac_loss"),
                "pert_pairs_ge_0.1": r2d.get("pairs_ge_0.1"),
                "pert_pairs_ge_0.25": r2d.get("pairs_ge_0.25"),
                "pert_pairs_ge_0.5": r2d.get("pairs_ge_0.5"),
            }
            rows.append(row)

    combined = pd.DataFrame(rows)

    # Add cross-disease summaries (mean ARI by method for TF/targets)
    tf_ari = pd.read_csv("cross_disease_results/tf_transfer_ari.csv")
    tgt_ari = pd.read_csv("cross_disease_results/target_transfer_ari.csv")

    tf_mean = tf_ari.groupby("method", as_index=False)["ari"].mean().rename(columns={"ari": "xfer_tf_mean_ari"})
    tgt_mean = tgt_ari.groupby("method", as_index=False)["ari"].mean().rename(columns={"ari": "xfer_target_mean_ari"})

    combined = combined.merge(tf_mean, on="method", how="left").merge(tgt_mean, on="method", how="left")

    combined.to_csv(args.report_out, index=False)
    print(f"\nWrote combined report: {args.report_out}")


if __name__ == "__main__":
    main()

