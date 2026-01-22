#!/usr/bin/env python3
"""
Cross-disease transferability via ARI on intersections.

Robustness fixes:
- Strip whitespace from CSV column names.
- During merge, always read labels from suffixed columns (<col>_a / <col>_b),
  so we don't depend on merged retaining unsuffixed names.

Fairness control:
- Optional Infomap coarsening (keep top-K modules, merge others into -1; optional min-size).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


METHOD_TO_COL = {
    "baseline": "baseline_cluster",
    "prime_nonprime": "prime_cluster_nonprime",
    "prime_primecopy": "prime_cluster_primecopy",
    "directedlap": "directedlap_cluster",
    "infomap": "infomap_cluster",
}


def load_labels(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Strip whitespace / BOM-ish issues
    df.columns = [str(c).strip() for c in df.columns]
    if "gene" not in df.columns or "is_tf" not in df.columns:
        raise RuntimeError(f"{path}: missing required columns 'gene' and/or 'is_tf'. Got: {list(df.columns)}")

    # Validate clustering columns
    missing = []
    for _, col in METHOD_TO_COL.items():
        if col not in df.columns:
            missing.append(col)
    if missing:
        raise RuntimeError(f"{path}: missing clustering columns: {missing}. Got: {list(df.columns)}")
    return df


def coarsen_infomap(labels: pd.Series, topk: int | None = None, min_size: int | None = None) -> pd.Series:
    s = labels.copy()
    vc = s.value_counts()

    keep = set(vc.index)
    if topk is not None and topk > 0 and len(vc) > topk:
        keep = set(vc.nlargest(topk).index)

    if min_size is not None and min_size > 1:
        keep = keep.intersection(set(vc[vc >= min_size].index))

    return s.apply(lambda x: x if x in keep else -1)


def _to_int_array(series: pd.Series) -> np.ndarray:
    """
    Convert to integer labels. Drops NaNs safely before ARI.
    """
    s = pd.to_numeric(series, errors="coerce")
    ok = s.notna()
    return s[ok].astype(int).to_numpy(), ok.to_numpy()


def ari_on_intersection(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    col_a: str,
    col_b: str,
    mask_a: pd.Series,
    mask_b: pd.Series,
    min_overlap: int = 10,
    coarsen_infomap_a: tuple[int | None, int | None] | None = None,
    coarsen_infomap_b: tuple[int | None, int | None] | None = None,
) -> tuple[float | None, int]:
    """
    Compute ARI on the intersection of genes, restricted by masks.
    Always reads from suffixed columns after merge: <col>_a / <col>_b.
    """
    sub_a = df_a.loc[mask_a, ["gene", col_a]].copy()
    sub_b = df_b.loc[mask_b, ["gene", col_b]].copy()

    merged = sub_a.merge(sub_b, on="gene", how="inner", suffixes=("_a", "_b"))
    n = len(merged)
    if n < min_overlap:
        return None, n

    la = merged[f"{col_a}_a"]
    lb = merged[f"{col_b}_b"]

    # Optional infomap coarsening
    if coarsen_infomap_a is not None:
        topk, minsz = coarsen_infomap_a
        la = coarsen_infomap(la, topk=topk, min_size=minsz)
    if coarsen_infomap_b is not None:
        topk, minsz = coarsen_infomap_b
        lb = coarsen_infomap(lb, topk=topk, min_size=minsz)

    la_vals, ok_a = _to_int_array(la)
    lb_vals, ok_b = _to_int_array(lb)
    ok = ok_a & ok_b
    la_vals = pd.to_numeric(la, errors="coerce")[ok].astype(int).to_numpy()
    lb_vals = pd.to_numeric(lb, errors="coerce")[ok].astype(int).to_numpy()

    n2 = len(la_vals)
    if n2 < min_overlap:
        return None, int(n2)

    return float(adjusted_rand_score(la_vals, lb_vals)), int(n2)


def summarize(rows: list[dict], methods: list[str]) -> dict[str, dict]:
    out = {}
    for m in methods:
        vals = [r["ari"] for r in rows if r["method"] == m and r["ari"] is not None]
        overlaps = [r["n_overlap"] for r in rows if r["method"] == m and r["ari"] is not None]
        if not vals:
            out[m] = {"status": "insufficient overlap"}
        else:
            out[m] = {
                "status": "ok",
                "mean_ari": float(np.mean(vals)),
                "min_ari": float(np.min(vals)),
                "max_ari": float(np.max(vals)),
                "n_pairs": int(len(vals)),
                "mean_overlap": float(np.mean(overlaps)) if overlaps else float("nan"),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", default="pd,ad,als,hd,ms,epilepsy,scz")
    ap.add_argument("--outdir", default="cross_disease_results")
    ap.add_argument("--min-overlap-tf", type=int, default=10)
    ap.add_argument("--min-overlap-target", type=int, default=10)

    ap.add_argument("--coarsen-infomap-topk", type=int, default=0,
                    help="If >0, keep top-K Infomap modules and merge others into -1.")
    ap.add_argument("--coarsen-infomap-minsize", type=int, default=0,
                    help="If >0, merge Infomap modules smaller than this into -1.")

    args = ap.parse_args()

    prefixes = [p.strip() for p in args.prefixes.split(",") if p.strip()]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    topk = args.coarsen_infomap_topk if args.coarsen_infomap_topk > 0 else None
    minsz = args.coarsen_infomap_minsize if args.coarsen_infomap_minsize > 0 else None

    data = {}
    for p in prefixes:
        fn = f"{p}_prime_vs_baselines.csv"
        data[p] = load_labels(fn)

    methods = list(METHOD_TO_COL.keys())

    tf_rows: list[dict] = []
    tgt_rows: list[dict] = []

    for a, b in combinations(prefixes, 2):
        df_a, df_b = data[a], data[b]

        tf_mask_a = df_a["is_tf"] == 1
        tf_mask_b = df_b["is_tf"] == 1
        tgt_mask_a = df_a["is_tf"] == 0
        tgt_mask_b = df_b["is_tf"] == 0

        for m in methods:
            col = METHOD_TO_COL[m]

            ca = cb = None
            if m == "infomap" and (topk is not None or minsz is not None):
                ca = (topk, minsz)
                cb = (topk, minsz)

            ari_tf, n_tf = ari_on_intersection(
                df_a, df_b, col, col, tf_mask_a, tf_mask_b,
                min_overlap=args.min_overlap_tf,
                coarsen_infomap_a=ca, coarsen_infomap_b=cb,
            )
            tf_rows.append({"pair": f"{a}-{b}", "method": m, "ari": ari_tf, "n_overlap": n_tf})

            ari_t, n_t = ari_on_intersection(
                df_a, df_b, col, col, tgt_mask_a, tgt_mask_b,
                min_overlap=args.min_overlap_target,
                coarsen_infomap_a=ca, coarsen_infomap_b=cb,
            )
            tgt_rows.append({"pair": f"{a}-{b}", "method": m, "ari": ari_t, "n_overlap": n_t})

    tf_df = pd.DataFrame(tf_rows)
    tgt_df = pd.DataFrame(tgt_rows)

    tf_path = outdir / "tf_transfer_ari.csv"
    tgt_path = outdir / "target_transfer_ari.csv"
    tf_df.to_csv(tf_path, index=False)
    tgt_df.to_csv(tgt_path, index=False)

    tf_sum = summarize(tf_rows, methods)
    tgt_sum = summarize(tgt_rows, methods)

    lines = []
    lines.append("Cross-disease transferability (ARI on intersections)\n")
    if topk or minsz:
        lines.append(f"Infomap coarsening: topk={topk} minsize={minsz}\n")

    lines.append("TF programs:")
    for m in methods:
        s = tf_sum[m]
        if s["status"] != "ok":
            lines.append(f"  {m:>15s}: (insufficient overlap)")
        else:
            lines.append(
                f"  {m:>15s}: mean_ari={s['mean_ari']:.3f} (min={s['min_ari']:.3f}, max={s['max_ari']:.3f}, "
                f"n_pairs={s['n_pairs']}) | mean_overlap={s['mean_overlap']:.1f}"
            )

    lines.append("\nTarget programs:")
    for m in methods:
        s = tgt_sum[m]
        if s["status"] != "ok":
            lines.append(f"  {m:>15s}: (insufficient overlap)")
        else:
            lines.append(
                f"  {m:>15s}: mean_ari={s['mean_ari']:.3f} (min={s['min_ari']:.3f}, max={s['max_ari']:.3f}, "
                f"n_pairs={s['n_pairs']}) | mean_overlap={s['mean_overlap']:.1f}"
            )

    lines.append("\nPer-pair details (TF):")
    for r in tf_rows:
        if r["ari"] is None:
            continue
        lines.append(f"  {r['pair']:>10s}  {r['method']:<14s} ari={r['ari']}  overlap={r['n_overlap']}")

    lines.append("\nPer-pair details (Target):")
    for r in tgt_rows:
        if r["ari"] is None:
            continue
        lines.append(f"  {r['pair']:>10s}  {r['method']:<14s} ari={r['ari']}  overlap={r['n_overlap']}")

    summary_path = outdir / "summary.txt"
    summary_path.write_text("\n".join(lines))

    print("Saved:")
    print(f"  {tf_path}")
    print(f"  {tgt_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()

