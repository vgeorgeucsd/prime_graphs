# plot_epsilon_sweep.py
from __future__ import annotations

import argparse
from pathlib import Path
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_one(prefix: str, indir: Path, outdir: Path):
    f = indir / f"{prefix}_epsilon_sweep.csv"
    if not f.exists():
        return

    df = pd.read_csv(f).sort_values("eps_self")

    # Optional rewired
    rewired_files = list(indir.glob(f"{prefix}_epsilon_sweep_rewired.csv"))
    dfw = pd.read_csv(rewired_files[0]) if rewired_files else None

    outdir.mkdir(parents=True, exist_ok=True)

    def _plot(y, ylabel, fname):
        plt.figure()
        plt.plot(df["eps_self"].values, df[y].values, marker="o", label="orig")
        if dfw is not None:
            # average over reps at each epsilon
            g = dfw.groupby("eps_self")[y].mean().reset_index().sort_values("eps_self")
            plt.plot(g["eps_self"].values, g[y].values, marker="o", label="rewired(mean)")
        plt.xscale("symlog", linthresh=1e-6)
        plt.xlabel("self_loop_weight ε (B = A + ε I)")
        plt.ylabel(ylabel)
        plt.title(f"{prefix}: {ylabel} vs ε")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / fname, dpi=200)
        plt.close()

    _plot("role_mismatch", "Role mismatch (nonprime vs primecopy)", f"{prefix}_eps_role_mismatch.png")
    _plot("role_ari", "Role ARI (nonprime vs primecopy)", f"{prefix}_eps_role_ari.png")
    _plot("mean_top1_mass", "Mean top-1 mass (flow concentration)", f"{prefix}_eps_top1_mass.png")
    _plot("mean_row_entropy", "Mean row entropy (flow spread)", f"{prefix}_eps_entropy.png")
    _plot("mean_max_frac_loss", "Mean max frac loss (perturb locality)", f"{prefix}_eps_perturb_proxy.png")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="epsilon_sweeps")
    ap.add_argument("--outdir", default="figs_eps")
    ap.add_argument("--prefixes", default="", help="Comma-separated prefixes; if empty, auto-detect from *_epsilon_sweep.csv")
    args = ap.parse_args()

    indir = Path(args.indir)
    outdir = Path(args.outdir)

    if args.prefixes.strip():
        prefixes = [p.strip() for p in args.prefixes.split(",") if p.strip()]
    else:
        prefixes = sorted([
            Path(x).name.split("_epsilon_sweep.csv")[0]
            for x in glob.glob(str(indir / "*_epsilon_sweep.csv"))
        ])

    for p in prefixes:
        plot_one(p, indir, outdir)

    print("Wrote figures to:", outdir)

if __name__ == "__main__":
    main()

