#!/usr/bin/env python3
"""
g:Profiler enrichment for best eligible target cluster per method.

Inputs:
  - pd_prime_vs_baselines.csv
  - ot_cluster_best_per_method.csv

Outputs:
  - gprofiler_results/<method>_cluster<id>_enrichment.csv
  - gprofiler_results/summary_top_terms.csv
  - gprofiler_results/cache/*.json (API response cache)

Install:
  pip install pandas numpy requests

Run:
  python gprofiler_enrichment.py \
    --clusters ot_cluster_best_per_method.csv \
    --labels pd_prime_vs_baselines.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd
import numpy as np
import requests


GPROFILER_GOST_PROFILE = "https://biit.cs.ut.ee/gprofiler/api/gost/profile"  # g:GOSt API base :contentReference[oaicite:1]{index=1}


def gprofiler_profile(
    genes: List[str],
    organism: str = "hsapiens",
    user_threshold: float = 0.05,
    sources: List[str] | None = None,
    no_iea: bool = False,
    domain_scope: str = "annotated",
    timeout: int = 90,
) -> Dict[str, Any]:
    """
    Call g:Profiler g:GOSt API.

    Minimal settings:
      - organism: hsapiens
      - domain_scope: 'annotated' (genes with annotations) or 'known'
    """
    payload = {
        "organism": organism,
        "query": genes,
        "user_threshold": user_threshold,
        "significance_threshold_method": "fdr",
        "domain_scope": domain_scope,
        "no_iea": bool(no_iea),
    }
    if sources:
        payload["sources"] = sources

    r = requests.post(GPROFILER_GOST_PROFILE, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_cached_json(cache_path: Path) -> Dict[str, Any] | None:
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    return None


def save_cached_json(cache_path: Path, data: Dict[str, Any]) -> None:
    cache_path.write_text(json.dumps(data))


def extract_cluster_gene_list(
    labels_df: pd.DataFrame,
    method: str,
    cluster_id: int,
) -> List[str]:
    """
    Returns TARGET-ONLY gene symbols in the specified method cluster.
    """
    method_to_col = {
        "baseline": "baseline_cluster",
        "prime_nonprime": "prime_cluster_nonprime",
        "directedlap": "directedlap_cluster",
        "infomap": "infomap_cluster",
    }
    if method not in method_to_col:
        raise ValueError(f"Unknown method '{method}' in ot_cluster_best_per_method.csv")

    col = method_to_col[method]
    df = labels_df.copy()
    df["ot_score"] = pd.to_numeric(df["ot_score"], errors="coerce")

    # targets only
    df = df[df["is_tf"] == 0].copy()
    df = df.dropna(subset=[col])

    genes = df[df[col].astype(int) == int(cluster_id)]["gene"].astype(str).tolist()
    # de-dup & clean
    genes = sorted({g.strip().upper() for g in genes if g and isinstance(g, str)})
    return genes


def results_to_dataframe(resp: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert g:Profiler response to a tidy DataFrame.
    """
    res = resp.get("result", [])
    if not isinstance(res, list) or len(res) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(res)

    # Keep a compact set of useful columns (if present)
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

    # Sort by p-value if present
    if "p_value" in df.columns:
        df = df.sort_values("p_value", ascending=True)

    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", default="ot_cluster_best_per_method.csv", help="Best clusters per method")
    ap.add_argument("--labels", default="pd_prime_vs_baselines.csv", help="Node labels/OT file")
    ap.add_argument("--outdir", default="gprofiler_results", help="Output directory")
    ap.add_argument("--organism", default="hsapiens", help="g:Profiler organism (default hsapiens)")
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR threshold (default 0.05)")
    ap.add_argument(
        "--sources",
        default="GO:BP,GO:MF,GO:CC,REAC,WP,KEGG",
        help="Comma-separated sources (default includes GO + Reactome + WikiPathways + KEGG)",
    )
    ap.add_argument("--no-iea", action="store_true", help="Exclude IEA annotations (more conservative)")
    ap.add_argument("--domain-scope", default="annotated", choices=["annotated", "known"], help="Domain scope")
    args = ap.parse_args()

    clusters_df = pd.read_csv(args.clusters)
    labels_df = pd.read_csv(args.labels)

    outdir = Path(args.outdir)
    cache_dir = outdir / "cache"
    ensure_dir(outdir)
    ensure_dir(cache_dir)

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    summary_rows = []

    for _, row in clusters_df.iterrows():
        method = str(row["method"])
        cluster_id = int(row["cluster"])

        genes = extract_cluster_gene_list(labels_df, method, cluster_id)
        if len(genes) < 5:
            print(f"[WARN] {method} cluster {cluster_id} has only {len(genes)} target genes; skipping enrichment.")
            continue

        cache_key = f"{method}_cluster{cluster_id}_n{len(genes)}_{args.organism}_alpha{args.alpha}_noiea{int(args.no_iea)}_{args.domain_scope}.json"
        cache_path = cache_dir / cache_key

        resp = load_cached_json(cache_path)
        if resp is None:
            print(f"Querying g:Profiler for {method} cluster={cluster_id} (n={len(genes)}) ...")
            resp = gprofiler_profile(
                genes=genes,
                organism=args.organism,
                user_threshold=args.alpha,
                sources=sources,
                no_iea=args.no_iea,
                domain_scope=args.domain_scope,
            )
            save_cached_json(cache_path, resp)
        else:
            print(f"Using cached g:Profiler response for {method} cluster={cluster_id} (n={len(genes)})")

        df_res = results_to_dataframe(resp)
        out_csv = outdir / f"{method}_cluster{cluster_id}_enrichment.csv"
        df_res.to_csv(out_csv, index=False)

        # Grab top terms for summary
        if len(df_res) > 0:
            topk = df_res.head(10).copy()
            for _, tr in topk.iterrows():
                summary_rows.append(
                    {
                        "method": method,
                        "cluster": cluster_id,
                        "n_genes": len(genes),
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
                    "method": method,
                    "cluster": cluster_id,
                    "n_genes": len(genes),
                    "source": None,
                    "term_id": None,
                    "term_name": None,
                    "p_value": None,
                    "intersection_size": None,
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary_out = outdir / "summary_top_terms.csv"
    summary.to_csv(summary_out, index=False)
    print(f"\nSaved summary: {summary_out}")
    print(f"Per-method enrichments written under: {outdir}/")


if __name__ == "__main__":
    main()

