#!/usr/bin/env python3
import argparse, os
import pandas as pd
from sklearn.metrics import adjusted_rand_score

def role_metrics(labels: pd.DataFrame, mask: pd.Series):
    out = labels.loc[mask, "prime_cluster_nonprime"].astype(int).values
    inn = labels.loc[mask, "prime_cluster_primecopy"].astype(int).values
    mismatch = (out != inn).mean() if len(out) else float("nan")
    ari = adjusted_rand_score(out, inn) if len(out) else float("nan")
    return mismatch, ari, len(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", required=True, help="Comma-separated: pd,ad,als,...")
    ap.add_argument("--out", default="role_asymmetry_summary.csv")
    args = ap.parse_args()

    rows = []
    for p in [x.strip() for x in args.prefixes.split(",") if x.strip()]:
        labels_path = f"{p}_prime_vs_baselines.csv"
        flow_path   = f"program_flow_results_{p}/summary.csv"
        if not os.path.exists(labels_path):
            raise FileNotFoundError(labels_path)
        if not os.path.exists(flow_path):
            raise FileNotFoundError(flow_path)

        L = pd.read_csv(labels_path)

        # node-level role asymmetry
        all_mask = pd.Series([True] * len(L))
        tf_mask = (L["is_tf"] == 1)
        tgt_mask = (L["is_tf"] == 0)

        all_mis, all_ari, n_all = role_metrics(L, all_mask)
        tf_mis, tf_ari, n_tf = role_metrics(L, tf_mask)
        tg_mis, tg_ari, n_tg = role_metrics(L, tgt_mask)

        # edge-level modular control summaries (hub-normalized)
        F = pd.read_csv(flow_path)
        # rows are methods (baseline, directedlap, infomap, prime_role_split)
        def grab(method):
            r = F.loc[F["method"] == method].iloc[0]
            return dict(
                mean_top1_mass=r["mean_top1_mass"],
                hubnorm_mean_top1_mass=r.get("hubnorm_mean_top1_mass", float("nan")),
                mean_row_entropy=r["mean_row_entropy"],
                hubnorm_mean_row_entropy=r.get("hubnorm_mean_row_entropy", float("nan")),
            )

        base = grab("baseline")
        prime = grab("prime_role_split")

        rows.append({
            "disease": p,
            "n_genes": n_all,
            "n_tfs": n_tf,
            "n_targets": n_tg,
            "role_mismatch_all": all_mis,
            "role_ari_all": all_ari,
            "role_mismatch_tf": tf_mis,
            "role_ari_tf": tf_ari,
            "role_mismatch_target": tg_mis,
            "role_ari_target": tg_ari,
            "baseline_hubnorm_top1": base["hubnorm_mean_top1_mass"],
            "prime_hubnorm_top1": prime["hubnorm_mean_top1_mass"],
            "delta_control_hubnorm_top1": prime["hubnorm_mean_top1_mass"] - base["hubnorm_mean_top1_mass"],
            "baseline_hubnorm_entropy": base["hubnorm_mean_row_entropy"],
            "prime_hubnorm_entropy": prime["hubnorm_mean_row_entropy"],
            "delta_control_hubnorm_entropy": prime["hubnorm_mean_row_entropy"] - base["hubnorm_mean_row_entropy"],
        })

    out = pd.DataFrame(rows).sort_values("disease")
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(out)} diseases")

if __name__ == "__main__":
    main()

