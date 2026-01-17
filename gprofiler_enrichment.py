#!/usr/bin/env python3
"""
g:Profiler enrichment for target clusters selected by OT statistics (default: OT mean).

DEFAULTS (recommended):
- Select top 5 target clusters per method by OT mean (descending)
- Only clusters with >=10 scored targets are eligible
- Background = targets_all (custom network-universe) by default

Inputs:
  - pd_prime_vs_baselines.csv
  - ot_cluster_summary_targets_allclusters.csv   (from ot_score_analysis.py)

Outputs:
  - gprofiler_results/<background>/enrichments/<method>_cluster<id>_enrichment.csv
  - gprofiler_results/<background>/summary_top_terms.csv
  - gprofiler_results/<background>/cache/*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import pandas as pd
import requests


GPROFILER_GOST_PROFILE = "https://biit.cs.ut.ee/gprofiler/api/gost/profile"

METHOD_TO_COL = {
    "baseline": "baseline_cluster",
    "prime_nonprime": "prime_cluster_nonprime",
    "prime_primecopy": "prime_cluster_primecopy",   # <-- NEW
    "directedlap": "directedlap_cluster",
    "infomap": "infomap_cluster",
}

# -------------------------
# IO helpers
# -------------------------

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_cached_json(cache_path: Path) -> Dict[str, Any] | None:
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    return None


def save_cached_json(cache_path: Path, data: Dict[str, Any]) -> None:
    cache_path.write_text(json.dumps(data))


# -------------------------
# g:Profiler REST call
# -------------------------

def gprofiler_profile(
    genes: List[str],
    organism: str = "hsapiens",
    user_threshold: float = 0.05,
    sources: List[str] | None = None,
    no_iea: bool = False,
    domain_scope: str = "annotated",
    background: List[str] | None = None,
    timeout: int = 90,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "organism": organism,
        "query": genes,
        "user_threshold": float(user_threshold),
        "significance_threshold_method": "fdr",
        "domain_scope": domain_scope,
        "no_iea": bool(no_iea),
    }
    if sources:
        payload["sources"] = sources
    if background is not None:
        payload["background"] = background

    r = requests.post(GPROFILER_GOST_PROFILE, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"g:Profiler HTTP {r.status_code}: {r.text[:2000]}")
    return r.json()


def results_to_dataframe(resp: Dict[str, Any]) -> pd.DataFrame:
    res = resp.get("result", [])
    if not isinstance(res, list) or len(res) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(res)

    keep = []
    for c in [
        "source", "native", "name", "p_value", "significant",
        "term_size", "query_size", "intersection_size",
        "precision", "recall", "effective_domain_size",
    ]:
        if c in df.columns:
            keep.append(c)
    if keep:
        df = df[keep]

    if "p_value" in df.columns:
        df = df.sort_values("p_value", ascending=True)

    return df.reset_index(drop=True)


# -------------------------
# Background construction
# -------------------------

def build_background(labels_df: pd.DataFrame, mode: str) -> Tuple[str, List[str] | None]:
    """
    Returns (domain_scope, background_or_None)
      - none -> ('annotated', None)
      - targets_all -> ('custom', all target genes)
      - targets_scored -> ('custom', target genes with non-null OT score)
    """
    mode = mode.lower().strip()
    if mode == "none":
        return "annotated", None

    df = labels_df.copy()
    df["is_tf"] = pd.to_numeric(df["is_tf"], errors="coerce")
    df["ot_score"] = pd.to_numeric(df.get("ot_score", np.nan), errors="coerce")

    targets = df[df["is_tf"] == 0].copy()

    if mode == "targets_all":
        bg = sorted({g.strip().upper() for g in targets["gene"].astype(str).tolist() if g and g != "nan"})
        return "custom", bg

    if mode == "targets_scored":
        targets_scored = targets.dropna(subset=["ot_score"]).copy()
        bg = sorted({g.strip().upper() for g in targets_scored["gene"].astype(str).tolist() if g and g != "nan"})
        return "custom", bg

    raise ValueError("background must be one of: none, targets_all, targets_scored")


# -------------------------
# Cluster gene extraction (targets-only)
# -------------------------

def extract_cluster_gene_list_targets_only(labels_df: pd.DataFrame, method: str, cluster_id: int) -> List[str]:
    if method not in METHOD_TO_COL:
        raise ValueError(f"Unknown method '{method}'")
    col = METHOD_TO_COL[method]

    df = labels_df.copy()
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_tf"] = pd.to_numeric(df["is_tf"], errors="coerce")

    df = df[df["is_tf"] == 0].copy()
    df = df.dropna(subset=[col])

    genes = df[df[col].astype(int) == int(cluster_id)]["gene"].astype(str).tolist()
    genes = sorted({g.strip().upper() for g in genes if isinstance(g, str) and g.strip() and g != "nan"})
    return genes


# -------------------------
# Cluster selection by OT stats
# -------------------------

def select_clusters_by_ot(
    ot_summary_allclusters: pd.DataFrame,
    method: str,
    topk: int,
    min_cluster_size: int,
    select_by: str = "ot_mean",
) -> pd.DataFrame:
    """
    Returns a DataFrame of selected clusters for a method (cluster id + OT stats).
    """
    df = ot_summary_allclusters.copy()
    df = df[df["method"] == method].copy()
    df["n_targets_scored"] = pd.to_numeric(df["n_targets_scored"], errors="coerce")
    df["ot_mean"] = pd.to_numeric(df["ot_mean"], errors="coerce")
    df["high_fold_enrichment"] = pd.to_numeric(df.get("high_fold_enrichment", np.nan), errors="coerce")

    df = df[df["n_targets_scored"] >= min_cluster_size].copy()

    if select_by == "ot_mean":
        df = df.sort_values(["ot_mean", "n_targets_scored"], ascending=[False, False])
    elif select_by == "ot_fold":
        df = df.sort_values(["high_fold_enrichment", "n_targets_scored"], ascending=[False, False])
    else:
        raise ValueError("select_by must be one of: ot_mean, ot_fold")

    return df.head(topk).reset_index(drop=True)


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="pd_prime_vs_baselines.csv", help="Input CSV from run_compare.py")
    ap.add_argument("--ot-summary", default="ot_cluster_summary_targets_allclusters.csv",
                    help="OT cluster summary (all clusters) from ot_score_analysis.py")
    ap.add_argument("--outdir", default="gprofiler_results", help="Output directory")
    ap.add_argument("--organism", default="hsapiens", help="g:Profiler organism")
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR threshold (try 0.2 or 1.0 for exploratory)")
    ap.add_argument("--no-iea", action="store_true", help="Exclude IEA annotations")
    ap.add_argument(
        "--sources",
        default="GO:BP,GO:MF,GO:CC,REAC,WP,KEGG",
        help="Comma-separated sources",
    )
    ap.add_argument(
        "--background",
        default="targets_all",
        choices=["none", "targets_all", "targets_scored"],
        help="Background mode (default targets_all)",
    )
    ap.add_argument(
        "--select-by",
        default="ot_mean",
        choices=["ot_mean", "ot_fold"],
        help="Cluster ranking criterion (default ot_mean)",
    )
    ap.add_argument("--topk", type=int, default=5, help="Top-k clusters per method (default 5)")
    ap.add_argument("--min-cluster-size", type=int, default=10, help="Min scored targets per cluster (default 10)")
    ap.add_argument("--min-genes", type=int, default=8, help="Skip enrichment if gene list smaller than this")
    ap.add_argument("--force-refresh", action="store_true", help="Ignore cached API responses and re-query")
    args = ap.parse_args()

    labels_df = pd.read_csv(args.labels)
    ot_sum = pd.read_csv(args.ot_summary)

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    domain_scope, background = build_background(labels_df, args.background)
    if domain_scope == "custom" and (background is None or len(background) < 10):
        raise RuntimeError(f"Custom background '{args.background}' is too small or empty.")

    base_outdir = Path(args.outdir) / args.background
    enrich_dir = base_outdir / "enrichments"
    cache_dir = base_outdir / "cache"
    ensure_dir(enrich_dir)
    ensure_dir(cache_dir)

    summary_rows: List[Dict[str, Any]] = []

    for method in METHOD_TO_COL.keys():
        selected = select_clusters_by_ot(
            ot_summary_allclusters=ot_sum,
            method=method,
            topk=args.topk,
            min_cluster_size=args.min_cluster_size,
            select_by=args.select_by,
        )

        print(f"[{method}] selected {len(selected)} clusters by {args.select_by} (topk={args.topk}, min_size={args.min_cluster_size})")
        if len(selected) == 0:
            continue

        for _, row in selected.iterrows():
            cluster_id = int(row["cluster"])
            genes = extract_cluster_gene_list_targets_only(labels_df, method, cluster_id)
            if len(genes) < args.min_genes:
                print(f"[WARN] {method} cluster {cluster_id} has only {len(genes)} genes; skipping")
                continue

            bgN = 0 if background is None else len(background)
            cache_key = (
                f"{method}_cluster{cluster_id}_n{len(genes)}_{args.organism}_alpha{args.alpha}_"
                f"noiea{int(args.no_iea)}_{domain_scope}_bg{args.background}_bgN{bgN}_"
                f"sel{args.select_by}_sources{'-'.join(sources)}.json"
            )
            cache_path = cache_dir / cache_key

            resp = None if args.force_refresh else load_cached_json(cache_path)
            if resp is None:
                print(f"Querying g:Profiler [{args.background}] {method} cluster={cluster_id} (n={len(genes)}) ...")
                resp = gprofiler_profile(
                    genes=genes,
                    organism=args.organism,
                    user_threshold=args.alpha,
                    sources=sources,
                    no_iea=args.no_iea,
                    domain_scope=domain_scope,
                    background=background,
                )
                save_cached_json(cache_path, resp)
            else:
                print(f"Using cached g:Profiler [{args.background}] {method} cluster={cluster_id} (n={len(genes)})")

            df_res = results_to_dataframe(resp)
            out_csv = enrich_dir / f"{method}_cluster{cluster_id}_enrichment.csv"
            df_res.to_csv(out_csv, index=False)

            status = "OK" if len(df_res) > 0 else "NO_TERMS_RETURNED"

            # Keep some OT metadata in the summary
            cluster_meta = {
                "background": args.background,
                "method": method,
                "cluster": cluster_id,
                "n_genes": len(genes),
                "status": status,
                "ot_mean": float(row.get("ot_mean", np.nan)),
                "ot_median": float(row.get("ot_median", np.nan)) if "ot_median" in row else np.nan,
                "n_targets_scored": int(row.get("n_targets_scored", len(genes))),
                "select_by": args.select_by,
            }

            if len(df_res) > 0:
                top_terms = df_res.head(10)
                for _, tr in top_terms.iterrows():
                    summary_rows.append(
                        {
                            **cluster_meta,
                            "source": tr.get("source"),
                            "term_id": tr.get("native"),
                            "term_name": tr.get("name"),
                            "p_value": tr.get("p_value"),
                            "intersection_size": tr.get("intersection_size"),
                        }
                    )
            else:
                summary_rows.append(
                    {
                        **cluster_meta,
                        "source": None,
                        "term_id": None,
                        "term_name": None,
                        "p_value": None,
                        "intersection_size": None,
                    }
                )

    summary = pd.DataFrame(summary_rows)
    summary_out = base_outdir / "summary_top_terms.csv"
    summary.to_csv(summary_out, index=False)

    print(f"\nSaved summary: {summary_out}")
    print(f"Per-cluster enrichment CSVs: {enrich_dir}/")
    print("Tip: If custom background yields mostly NO_TERMS_RETURNED at alpha=0.05, try --alpha 0.2 or --alpha 1.0.")


if __name__ == "__main__":
    main()

