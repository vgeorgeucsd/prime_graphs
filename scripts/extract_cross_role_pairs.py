#!/usr/bin/env python3
"""
Extract "cross-role" edge candidates from a program import graph, for specific (out_role -> in_role) pairs.

Inputs:
  - labels CSV: e.g. software_results/eps_sweep/sklearn10_mod_eps0_prime_vs_baselines.csv
    must contain columns: node, prime_cluster_nonprime, prime_cluster_primecopy
  - edges CSV: e.g. software_results/sklearn10_mod_filtered_edges.csv
    columns: source,target

Outputs (under --outdir):
  - pair_{X}_to_{Y}_edges.csv
      rows: source,target,count (aggregated, after filtering to top providers/consumers)
  - pair_{X}_to_{Y}_providers.csv
      top providers (source) with counts within that pair
  - pair_{X}_to_{Y}_consumers.csv
      top consumers (target) with counts within that pair
  - pairs_summary.csv
      per pair: total_edges, unique_sources, unique_targets, top_source, top_target, etc.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


DEFAULT_PAIRS = [
    (1, 2),
    (3, 2),
    (0, 2),
    (7, 9),
    (2, 9),
]


def parse_pairs(pairs_str: str | None) -> list[tuple[int, int]]:
    """
    Parse pairs like: "1->2,3->2,0->2,7->9,2->9"
    """
    if not pairs_str:
        return DEFAULT_PAIRS
    out: list[tuple[int, int]] = []
    for tok in pairs_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "->" not in tok:
            raise ValueError(f"Bad pair token: {tok!r} (expected like 3->2)")
        a, b = tok.split("->", 1)
        out.append((int(a.strip()), int(b.strip())))
    return out


def ensure_columns(df: pd.DataFrame, cols: list[str], where: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{where}: missing columns: {missing}. Have: {list(df.columns)}")


def extract_pair_edges(
    labels_csv: Path,
    edges_csv: Path,
    outdir: Path,
    out_role: int,
    in_role: int,
    top_n: int = 10,
) -> dict:
    """
    Extract edges where:
      out_role == labels[source].prime_cluster_nonprime
      in_role  == labels[target].prime_cluster_primecopy

    We then restrict to the top_n providers and top_n consumers within that pair,
    to get a compact "vignette candidate" edge list.

    Returns a dict summary for pairs_summary.csv.
    """
    labels = pd.read_csv(labels_csv)
    ensure_columns(labels, ["node", "prime_cluster_nonprime", "prime_cluster_primecopy"], str(labels_csv))
    labels = labels.set_index("node")

    edges = pd.read_csv(edges_csv)
    ensure_columns(edges, ["source", "target"], str(edges_csv))

    # Keep only edges between nodes we have labels for
    edges = edges[edges["source"].isin(labels.index) & edges["target"].isin(labels.index)].copy()

    # Compute roles
    edges["out_role"] = edges["source"].map(labels["prime_cluster_nonprime"])
    edges["in_role"] = edges["target"].map(labels["prime_cluster_primecopy"])

    # Filter to requested pair
    sub = edges[(edges["out_role"] == out_role) & (edges["in_role"] == in_role)].copy()

    # Basic stats even if empty
    summary = {
        "out_role": out_role,
        "in_role": in_role,
        "total_edges": int(len(sub)),
        "unique_sources": int(sub["source"].nunique()),
        "unique_targets": int(sub["target"].nunique()),
        "top_source": "",
        "top_source_edges": 0,
        "top_target": "",
        "top_target_edges": 0,
        "top_n": top_n,
        "pair_edges_csv": "",
        "providers_csv": "",
        "consumers_csv": "",
    }

    pair_tag = f"pair_{out_role}_to_{in_role}"
    outdir.mkdir(parents=True, exist_ok=True)

    # If nothing there, still write empty artifacts (helpful for automation)
    if len(sub) == 0:
        pair_edges_path = outdir / f"{pair_tag}_edges.csv"
        providers_path = outdir / f"{pair_tag}_providers.csv"
        consumers_path = outdir / f"{pair_tag}_consumers.csv"

        pd.DataFrame(columns=["source", "target", "count"]).to_csv(pair_edges_path, index=False)
        pd.DataFrame(columns=["source", "edge_count"]).to_csv(providers_path, index=False)
        pd.DataFrame(columns=["target", "edge_count"]).to_csv(consumers_path, index=False)

        summary["pair_edges_csv"] = str(pair_edges_path)
        summary["providers_csv"] = str(providers_path)
        summary["consumers_csv"] = str(consumers_path)
        return summary

    # Top providers/consumers within this pair
    src_counts = sub["source"].value_counts()
    tgt_counts = sub["target"].value_counts()

    top_src = src_counts.head(top_n)
    top_tgt = tgt_counts.head(top_n)

    summary["top_source"] = str(top_src.index[0])
    summary["top_source_edges"] = int(top_src.iloc[0])
    summary["top_target"] = str(top_tgt.index[0])
    summary["top_target_edges"] = int(top_tgt.iloc[0])

    # Save provider/consumer lists (actionable: “here are the hot modules”)
    providers_path = outdir / f"{pair_tag}_providers.csv"
    consumers_path = outdir / f"{pair_tag}_consumers.csv"
    top_src.rename_axis("source").reset_index(name="edge_count").to_csv(providers_path, index=False)
    top_tgt.rename_axis("target").reset_index(name="edge_count").to_csv(consumers_path, index=False)

    # Restrict edges to top providers + top consumers for readability
    sub2 = sub[sub["source"].isin(top_src.index) & sub["target"].isin(top_tgt.index)].copy()

    # Aggregate exact (source,target) edges
    out = (
        sub2.groupby(["source", "target"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    pair_edges_path = outdir / f"{pair_tag}_edges.csv"
    out.to_csv(pair_edges_path, index=False)

    summary["pair_edges_csv"] = str(pair_edges_path)
    summary["providers_csv"] = str(providers_path)
    summary["consumers_csv"] = str(consumers_path)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, type=Path, help="prime_vs_baselines labels CSV (node, prime_cluster_nonprime, prime_cluster_primecopy)")
    ap.add_argument("--edges", required=True, type=Path, help="filtered edges CSV (source,target)")
    ap.add_argument("--outdir", required=True, type=Path, help="output directory for pair CSVs")
    ap.add_argument("--pairs", default=None, help='comma list like "1->2,3->2,0->2,7->9,2->9" (default: common candidates)')
    ap.add_argument("--top-n", default=10, type=int, help="top providers + top consumers per pair")
    args = ap.parse_args()

    pairs = parse_pairs(args.pairs)

    rows = []
    for (out_role, in_role) in pairs:
        s = extract_pair_edges(
            labels_csv=args.labels,
            edges_csv=args.edges,
            outdir=args.outdir,
            out_role=out_role,
            in_role=in_role,
            top_n=args.top_n,
        )
        rows.append(s)
        print(f"[OK] {out_role}->{in_role}: edges={s['total_edges']} providers={s['unique_sources']} consumers={s['unique_targets']}")
        print(f"     top_source={s['top_source']} ({s['top_source_edges']})")
        print(f"     top_target={s['top_target']} ({s['top_target_edges']})")
        print(f"     wrote: {s['pair_edges_csv']}")

    summary_path = args.outdir / "pairs_summary.csv"
    pd.DataFrame(rows).sort_values(["total_edges", "unique_sources", "unique_targets"], ascending=False).to_csv(summary_path, index=False)
    print(f"[DONE] wrote {summary_path}")


if __name__ == "__main__":
    main()

