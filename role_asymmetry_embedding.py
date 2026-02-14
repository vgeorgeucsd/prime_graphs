#!/usr/bin/env python3
import argparse
import os
import numpy as np
import pandas as pd

def load_np(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return np.load(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", required=True, help="Comma-separated: pd,ad,als,hd,ms,epilepsy,scz")
    ap.add_argument("--out", default="role_asymmetry_embedding_summary.csv")
    ap.add_argument("--topk", type=int, default=20, help="Top asymmetric genes to save per disease")
    args = ap.parse_args()

    rows = []
    top_rows = []

    for pref in [p.strip() for p in args.prefixes.split(",") if p.strip()]:
        labels_csv = f"{pref}_prime_vs_baselines.csv"
        emb_npy = f"{pref}_prime_embedding.npy"  # produced by run_compare.py (see File 2 change)
        if not os.path.exists(labels_csv):
            raise FileNotFoundError(labels_csv)
        X = load_np(emb_npy)

        L = pd.read_csv(labels_csv)
        n = L["gene"].nunique()
        if X.shape[0] != 2 * n:
            raise RuntimeError(f"{pref}: embedding rows {X.shape[0]} != 2n ({2*n})")

        X_out = X[:n, :]
        X_in  = X[n:, :]

        # L2 asymmetry per gene
        asym = np.linalg.norm(X_out - X_in, axis=1)
        L = L.copy()
        L["role_asym_l2"] = asym

        # Summaries
        def summarize(mask, name):
            vals = L.loc[mask, "role_asym_l2"].values
            return {
                f"{name}_n": int(mask.sum()),
                f"{name}_mean": float(np.mean(vals)) if len(vals) else float("nan"),
                f"{name}_median": float(np.median(vals)) if len(vals) else float("nan"),
                f"{name}_p90": float(np.quantile(vals, 0.90)) if len(vals) else float("nan"),
            }

        all_mask = np.ones(len(L), dtype=bool)
        tf_mask = (L["is_tf"] == 1).values
        tgt_mask = (L["is_tf"] == 0).values

        r = {"disease": pref, "n_genes": int(n), "embed_dim": int(X.shape[1])}
        r.update(summarize(all_mask, "all"))
        r.update(summarize(tf_mask, "tf"))
        r.update(summarize(tgt_mask, "target"))
        rows.append(r)

        # Top asymmetric genes
        top = L.sort_values("role_asym_l2", ascending=False).head(args.topk)
        for _, rr in top.iterrows():
            top_rows.append({
                "disease": pref,
                "gene": rr["gene"],
                "is_tf": int(rr["is_tf"]),
                "ot_score": rr.get("ot_score", np.nan),
                "role_asym_l2": rr["role_asym_l2"],
                "prime_out": int(rr["prime_cluster_nonprime"]),
                "prime_in": int(rr["prime_cluster_primecopy"]),
            })

    out = pd.DataFrame(rows).sort_values("disease")
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(out)} diseases)")

    top_out = "role_asymmetry_embedding_top_genes.csv"
    pd.DataFrame(top_rows).to_csv(top_out, index=False)
    print(f"Wrote {top_out}")

if __name__ == "__main__":
    main()

