#!/usr/bin/env python3
"""
Compute clustering transferability across versions of the same package:
ARI(labels_v1, labels_v2) on node intersections.

Reads:
  results/<pkg>/<ver>/labels.csv

Writes:
  transfer/within_package_transfer.csv
"""
from __future__ import annotations

import argparse
import glob
import os
from itertools import combinations
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.metrics import adjusted_rand_score


def load_labels(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "node" not in df.columns:
        raise ValueError(f"Expected 'node' in {path}")
    return df


def ari_on_intersection(df1: pd.DataFrame, df2: pd.DataFrame, col: str) -> Tuple[float, int]:
    m = df1[["node", col]].merge(df2[["node", col]], on="node", suffixes=("_a", "_b"))
    if len(m) < 2:
        return float("nan"), len(m)
    return float(adjusted_rand_score(m[f"{col}_a"], m[f"{col}_b"])), int(len(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--packages", required=True, help="Comma-separated packages to analyze")
    ap.add_argument("--outdir", default="transfer")
    args = ap.parse_args()

    pkgs = [p.strip() for p in args.packages.split(",") if p.strip()]
    os.makedirs(args.outdir, exist_ok=True)

    rows: List[Dict] = []
    for pkg in pkgs:
        label_paths = sorted(glob.glob(os.path.join(args.results_dir, pkg, "*", "labels.csv")))
        if len(label_paths) < 2:
            print(f"[skip] {pkg}: need >=2 versions with labels.csv")
            continue

        # map version -> df
        vers = []
        dfs = {}
        for lp in label_paths:
            ver = lp.split(os.sep)[-2]
            vers.append(ver)
            dfs[ver] = load_labels(lp)

        for v1, v2 in combinations(vers, 2):
            df1, df2 = dfs[v1], dfs[v2]
            for method_col in ["baseline_cluster", "infomap_cluster", "prime_src_cluster", "prime_dst_cluster"]:
                ari, n = ari_on_intersection(df1, df2, method_col)
                rows.append({
                    "package": pkg,
                    "v1": v1,
                    "v2": v2,
                    "method": method_col,
                    "ari": ari,
                    "n_overlap": n,
                })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.outdir, "within_package_transfer.csv"), index=False)
    print(f"Wrote: {os.path.join(args.outdir, 'within_package_transfer.csv')} (rows={len(out)})")


if __name__ == "__main__":
    main()

