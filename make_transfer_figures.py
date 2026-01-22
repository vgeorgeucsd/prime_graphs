#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


METHODS = ["baseline","prime_nonprime","directedlap","infomap","prime_primecopy"]

GROUPS = {
    "neurodeg+MS": ["pd","ad","als","hd","ms"],
    "all7": ["pd","ad","als","hd","ms","epilepsy","scz"],
    "epilepsy–SCZ": ["epilepsy","scz"],
}


def parse_pair(pair: str):
    a,b = pair.split("-")
    return a,b


def make_square(df_method: pd.DataFrame, diseases: list[str]) -> np.ndarray:
    idx = {d:i for i,d in enumerate(diseases)}
    M = np.full((len(diseases), len(diseases)), np.nan)
    np.fill_diagonal(M, 1.0)

    for _, r in df_method.iterrows():
        a,b = parse_pair(r["pair"])
        if a in idx and b in idx:
            i,j = idx[a], idx[b]
            M[i,j] = r["ari"]
            M[j,i] = r["ari"]
    return M


def heatmap(M: np.ndarray, labels: list[str], title: str, outpath: Path):
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(111)
    im = ax.imshow(M, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf_csv", default="cross_disease_results_7/tf_transfer_ari.csv")
    ap.add_argument("--outdir", default="figs")
    ap.add_argument("--diseases", default="pd,ad,als,hd,ms,epilepsy,scz")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    diseases = [d.strip() for d in args.diseases.split(",") if d.strip()]

    df = pd.read_csv(args.tf_csv)
    df["ari"] = pd.to_numeric(df["ari"], errors="coerce")

    # Heatmaps per method
    for m in METHODS:
        sub = df[df["method"]==m].dropna(subset=["ari"])
        M = make_square(sub, diseases)
        heatmap(M, diseases, f"TF transfer ARI ({m})", outdir / f"tf_ari_heatmap_{m}.png")

    # Group mean barplot
    rows = []
    for gname, items in GROUPS.items():
        gset = set(items)
        for m in METHODS:
            sub = df[(df["method"]==m)].dropna(subset=["ari"])
            sub = sub[sub["pair"].apply(lambda p: (parse_pair(p)[0] in gset and parse_pair(p)[1] in gset))]
            rows.append({"group": gname, "method": m, "mean_ari": float(sub["ari"].mean()) if len(sub) else np.nan})

    gm = pd.DataFrame(rows)
    # plot baseline vs prime_nonprime vs infomap vs directedlap (keep it readable)
    plot_methods = ["baseline","prime_nonprime","directedlap","infomap"]
    gm = gm[gm["method"].isin(plot_methods)]

    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111)
    groups = list(GROUPS.keys())
    x = np.arange(len(groups))
    width = 0.2
    for i, m in enumerate(plot_methods):
        vals = [gm[(gm["group"]==g)&(gm["method"]==m)]["mean_ari"].values[0] for g in groups]
        ax.bar(x + (i-1.5)*width, vals, width=width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=15, ha="right")
    ax.set_ylabel("Mean TF ARI")
    ax.set_title("TF transferability by disease group")
    ax.legend()
    plt.tight_layout()
    fig.savefig(outdir / "tf_group_bar.png", dpi=200)
    plt.close(fig)

    print(f"Wrote figures to: {outdir}/")


if __name__ == "__main__":
    main()

