#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def barplot(df: pd.DataFrame, x: str, y: str, title: str, outpath: Path) -> None:
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111)
    ax.bar(df[x], df[y])
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def heatmap(matrix_csv: Path, title: str, outpath: Path) -> None:
    M = pd.read_csv(matrix_csv, index_col=0)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111)
    im = ax.imshow(M.values, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Target programs")
    ax.set_ylabel("TF programs")
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    ax.set_xticklabels(M.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(M.index, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="combined_report.csv", help="Combined report CSV from run_all_diseases.py")
    ap.add_argument("--figdir", default="figures", help="Output directory for figures")
    ap.add_argument("--prefixes", default="pd,ad,als", help="Comma-separated prefixes to make heatmaps for")
    args = ap.parse_args()

    figdir = Path(args.figdir)
    ensure_dir(figdir)

    df = pd.read_csv(args.report)

    # Aggregate across diseases for method-level bars
    method_order = ["prime_role_split", "infomap", "baseline", "directedlap"]

    # Experiment 1: mean top1 mass (average over diseases)
    f1 = (df.groupby("method", as_index=False)["flow_mean_top1_mass"].mean())
    f1["method"] = pd.Categorical(f1["method"], categories=method_order, ordered=True)
    f1 = f1.sort_values("method")
    barplot(f1, "method", "flow_mean_top1_mass", "Experiment 1: Flow concentration (mean top-1 mass)", figdir / "fig_flow_top1_mass.png")

    # Experiment 2: mean of max frac loss per TF program (average over diseases)
    f2 = (df.groupby("method", as_index=False)["pert_mean_max_frac_loss_per_tf"].mean())
    f2["method"] = pd.Categorical(f2["method"], categories=method_order, ordered=True)
    f2 = f2.sort_values("method")
    barplot(f2, "method", "pert_mean_max_frac_loss_per_tf", "Experiment 2: Perturbation sensitivity (mean max frac loss per TF program)", figdir / "fig_perturb_maxloss.png")

    # Experiment 3: transferability (already merged as columns)
    f3 = df.groupby("method", as_index=False)[["xfer_tf_mean_ari", "xfer_target_mean_ari"]].mean()
    f3["method"] = pd.Categorical(f3["method"], categories=method_order, ordered=True)
    f3 = f3.sort_values("method")

    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111)
    x = range(len(f3))
    ax.bar([i - 0.2 for i in x], f3["xfer_tf_mean_ari"], width=0.4, label="TF ARI")
    ax.bar([i + 0.2 for i in x], f3["xfer_target_mean_ari"], width=0.4, label="Target ARI")
    ax.set_xticks(list(x))
    ax.set_xticklabels(f3["method"], rotation=30, ha="right")
    ax.set_ylabel("Mean ARI")
    ax.set_title("Experiment 3: Cross-disease transferability (mean ARI)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(figdir / "fig_xfer_tf_target.png", dpi=200)
    plt.close(fig)

    # Heatmaps: prime flow per disease (from per-disease program_flow folders)
    for p in [s.strip() for s in args.prefixes.split(",") if s.strip()]:
        matrix_csv = Path(f"program_flow_results_{p}") / "flow_prime_role_split.csv"
        if matrix_csv.exists():
            heatmap(matrix_csv, f"{p.upper()} prime_role_split TF→target flow (counts)", figdir / f"heatmap_flow_prime_{p}.png")

    print(f"Wrote figures to: {figdir}/")


if __name__ == "__main__":
    main()

