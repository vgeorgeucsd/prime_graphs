#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def zscore(x, mu, sd):
    if sd is None or sd == 0 or np.isnan(sd):
        return np.nan
    return (x - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role-orig", required=True, help="role_metrics_summary.csv for original")
    ap.add_argument("--role-rewired", required=True, help="role_metrics_summary.csv for rewired")
    ap.add_argument("--transfer-agg", default="", help="optional transfer_*_agg.csv")
    ap.add_argument("--out", default="compare_original_vs_rewired.csv")
    args = ap.parse_args()

    orig = pd.read_csv(args.role_orig)
    rew = pd.read_csv(args.role_rewired)

    # identify rewired vs original by tag naming convention
    # We will group rewired by base tag (strip _rewXX)
    def base_tag(t: str) -> str:
        return t.split("_rew")[0]

    rew["base_tag"] = rew["tag"].map(base_tag)

    metrics = ["role_consistency", "role_transition_entropy", "flow_entropy", "flow_concentration_top1", "flow_edges"]

    rows = []
    for tag in orig["tag"].unique():
        o = orig[orig["tag"] == tag].iloc[0]
        base = tag
        rsub = rew[rew["base_tag"] == base]
        if len(rsub) == 0:
            continue

        for m in metrics:
            mu = float(rsub[m].mean())
            sd = float(rsub[m].std(ddof=1)) if len(rsub) > 1 else float("nan")
            x = float(o[m])
            rows.append({
                "tag": tag,
                "metric": m,
                "orig": x,
                "rewired_mean": mu,
                "rewired_std": sd,
                "z": zscore(x, mu, sd),
                "orig_minus_rewired_mean": x - mu,
                "collapse_ratio": (mu / x) if x not in (0.0, -0.0) else np.nan,
                "n_rewired": int(len(rsub)),
            })

    out = pd.DataFrame(rows).sort_values(["tag", "metric"])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print("[OK] wrote", out_path)

    # Optional: summarize transfer ARI if provided
    if args.transfer_agg:
        ta = pd.read_csv(args.transfer_agg)
        # Expect columns: dataset, condition, method, mean_ari
        # compute mean over rewired, compare to original
        ta["is_rewired"] = ta["condition"].astype(str).str.startswith("rewired_")
        summ = []
        for (dataset, method), g in ta.groupby(["dataset", "method"]):
            orig_row = g[g["condition"] == "original"]
            rew_rows = g[g["is_rewired"]]
            if len(orig_row) == 0 or len(rew_rows) == 0:
                continue
            orig_val = float(orig_row["mean_ari"].mean())
            rew_mu = float(rew_rows["mean_ari"].mean())
            rew_sd = float(rew_rows["mean_ari"].std(ddof=1)) if len(rew_rows) > 1 else float("nan")
            summ.append({
                "dataset": dataset,
                "method": method,
                "orig_mean_ari": orig_val,
                "rewired_mean_ari": rew_mu,
                "rewired_std_ari": rew_sd,
                "z": zscore(orig_val, rew_mu, rew_sd),
                "orig_minus_rewired": orig_val - rew_mu,
            })
        summ_df = pd.DataFrame(summ).sort_values(["dataset", "orig_minus_rewired"], ascending=[True, False])
        out2 = out_path.with_name(out_path.stem + "_transfer_summary.csv")
        summ_df.to_csv(out2, index=False)
        print("[OK] wrote", out2)


if __name__ == "__main__":
    main()

