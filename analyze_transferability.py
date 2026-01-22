#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


DEFAULT_GROUPS = {
    "neurodeg_ms": ["pd","ad","als","hd","ms"],
    "all7": ["pd","ad","als","hd","ms","epilepsy","scz"],
    "epilepsy_scz": ["epilepsy","scz"],
}

METHODS = ["baseline","prime_nonprime","prime_primecopy","directedlap","infomap"]


def parse_pair(pair: str):
    a,b = pair.split("-")
    return a,b


def in_group(pair: str, group: set[str]) -> bool:
    a,b = parse_pair(pair)
    return a in group and b in group


def best_worst(df: pd.DataFrame, method: str, k: int = 5):
    sub = df[df["method"]==method].dropna(subset=["ari"]).sort_values("ari", ascending=False)
    best = sub.head(k)
    worst = sub.tail(k).sort_values("ari", ascending=True)
    return best, worst


def group_means(df: pd.DataFrame, groups: dict[str, list[str]]):
    out = []
    for gname, items in groups.items():
        gset = set(items)
        for m in METHODS:
            sub = df[(df["method"]==m) & df["pair"].apply(lambda p: in_group(p, gset))].dropna(subset=["ari"])
            if len(sub)==0:
                out.append({"group": gname, "method": m, "mean_ari": np.nan, "n_pairs": 0})
            else:
                out.append({"group": gname, "method": m, "mean_ari": float(sub["ari"].mean()), "n_pairs": int(len(sub))})
    return pd.DataFrame(out)


def win_rate(df: pd.DataFrame, method_a: str, method_b: str):
    """
    Compare method_a vs method_b per pair. Returns win rate and summary stats of deltas.
    """
    a = df[df["method"]==method_a][["pair","ari"]].rename(columns={"ari":"ari_a"})
    b = df[df["method"]==method_b][["pair","ari"]].rename(columns={"ari":"ari_b"})
    m = a.merge(b, on="pair", how="inner")
    m = m.dropna(subset=["ari_a","ari_b"])
    if len(m)==0:
        return None, m
    m["delta"] = m["ari_a"] - m["ari_b"]
    win = (m["delta"]>0).mean()
    return {
        "n_pairs": int(len(m)),
        "win_rate": float(win),
        "mean_delta": float(m["delta"].mean()),
        "median_delta": float(m["delta"].median()),
        "min_delta": float(m["delta"].min()),
        "max_delta": float(m["delta"].max()),
    }, m.sort_values("delta", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf_csv", default="cross_disease_results_7/tf_transfer_ari.csv")
    ap.add_argument("--k", type=int, default=5, help="Top/bottom K pairs to print per method")
    ap.add_argument("--outdir", default="transfer_analysis", help="Where to write summary CSVs")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.tf_csv)
    # Ensure consistent
    df["ari"] = pd.to_numeric(df["ari"], errors="coerce")

    print("\n=== Best/Worst pairs per method (TF ARI) ===")
    for m in METHODS:
        best, worst = best_worst(df, m, k=args.k)
        print(f"\n[{m}] BEST")
        print(best.to_string(index=False))
        print(f"\n[{m}] WORST")
        print(worst.to_string(index=False))

    # Group means
    gm = group_means(df, DEFAULT_GROUPS)
    gm.to_csv(outdir/"tf_group_means.csv", index=False)
    print("\n=== Group means (written to tf_group_means.csv) ===")
    print(gm.pivot(index="method", columns="group", values="mean_ari").to_string())

    # Win rates
    for method in ["prime_nonprime","prime_primecopy","directedlap","infomap"]:
        stats, detail = win_rate(df, method, "baseline")
        if stats is None:
            continue
        detail.to_csv(outdir/f"tf_delta_{method}_minus_baseline.csv", index=False)
        print(f"\n=== {method} vs baseline win-rate ===")
        print(stats)
        print(f"Top +deltas saved: {outdir}/tf_delta_{method}_minus_baseline.csv")

    # Specifically prime_nonprime vs baseline by group
    print("\n=== prime_nonprime vs baseline by group ===")
    deltas = df[df["method"].isin(["prime_nonprime","baseline"])].copy()
    s, merged = win_rate(deltas, "prime_nonprime", "baseline")
    if s:
        for gname, items in DEFAULT_GROUPS.items():
            gset = set(items)
            sub = merged[merged["pair"].apply(lambda p: in_group(p, gset))]
            sub = sub.dropna(subset=["delta"])
            if len(sub):
                print(f"{gname}: n={len(sub)} win_rate={(sub['delta']>0).mean():.3f} mean_delta={sub['delta'].mean():.3f}")
            else:
                print(f"{gname}: n=0")

    print(f"\nWrote outputs under: {outdir}/")


if __name__ == "__main__":
    main()

