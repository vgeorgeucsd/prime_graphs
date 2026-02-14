#!/usr/bin/env python3
"""Degree-preserving rewiring control for cross-version transfer ARI.

Given:
  - edges_a.csv (source,target)
  - edges_b.csv (source,target)
  - labels_a.csv (node + *_cluster columns)
  - labels_b.csv (node + *_cluster columns)

We compute:
  - transfer ARI on real graphs (labels_a vs labels_b on node intersection)
  - transfer ARI on rewired graphs:
      for each trial:
        rewire edges_a and edges_b independently, preserving in/out degree
        re-run clustering methods on rewired graphs (same K)
        compute transfer ARI on node intersection

  -> report mean/std of rewired ARIs and drop vs real.

This shows the signal is not explained by degree distributions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import adjusted_rand_score

# use your existing clustering implementations
from prime_graphs.grn_utils import (
    adjacency_csr,
    baseline_symmetrize_clustering,
    prime_graph_clustering,
    directed_laplacian_clustering,
    infomap_clustering,
)

CLUSTER_COLS = [
    "baseline_cluster",
    "prime_cluster_nonprime",
    "prime_cluster_primecopy",
    "directedlap_cluster",
    "infomap_cluster",
]


def _read_edges_csv(path: Path) -> List[Tuple[str, str]]:
    df = pd.read_csv(path)
    if not {"source", "target"} <= set(df.columns):
        raise ValueError(f"{path} must have columns: source,target")
    df = df.drop_duplicates()
    return list(zip(df["source"].astype(str), df["target"].astype(str)))


def _build_ordered_digraph(edges: List[Tuple[str, str]]) -> Tuple[nx.DiGraph, List[str]]:
    G = nx.DiGraph()
    G.add_edges_from(edges)
    nodes = sorted(G.nodes())
    # rebuild as ordered graph to keep stable node order for infomap labels alignment
    G2 = nx.DiGraph()
    G2.add_nodes_from(nodes)
    G2.add_edges_from(G.edges())
    return G2, nodes


def _pick_id_col(df: pd.DataFrame) -> str:
    for c in ["node", "gene", "id", "name", "path", "module", "file"]:
        if c in df.columns:
            return c
    return df.columns[0]


def transfer_ari_from_label_files(labels_a: Path, labels_b: Path) -> pd.DataFrame:
    A = pd.read_csv(labels_a)
    B = pd.read_csv(labels_b)
    ida = _pick_id_col(A)
    idb = _pick_id_col(B)
    if ida != idb:
        B = B.rename(columns={idb: ida})

    cols = [c for c in CLUSTER_COLS if c in A.columns and c in B.columns]
    A = A[[ida] + cols]
    B = B[[ida] + cols]
    M = A.merge(B, on=ida, suffixes=("_a", "_b"))
    out = []
    for c in cols:
        ari = adjusted_rand_score(M[f"{c}_a"], M[f"{c}_b"])
        out.append({"method": c, "ari": float(ari), "n_overlap": int(len(M))})
    return pd.DataFrame(out)


def _run_all_methods_on_edges(
    edges: List[Tuple[str, str]],
    directed: bool,
    k: int,
    alpha: float,
    seed: int,
) -> pd.DataFrame:
    """
    Returns dataframe with:
      node, baseline_cluster, prime_cluster_nonprime, prime_cluster_primecopy,
      directedlap_cluster, infomap_cluster
    """
    G, nodes = _build_ordered_digraph(edges)
    A = adjacency_csr(G, nodes)

    # infomap labels must align with nodes order
    labels_infomap = infomap_clustering(G)
    infomap_modules = len(set(labels_infomap.tolist()))
    if infomap_modules <= 1:
        # still return something deterministic for control runs
        labels_infomap = np.zeros(len(nodes), dtype=int)

    # baseline + prime + directedlap
    labels_base = baseline_symmetrize_clustering(A, k=k, random_state=seed)
    labels_prime_non, labels_prime_prime = prime_graph_clustering(A, k=k, random_state=seed)

    # directed laplacian can be numerically finicky on some graphs; guard it
    try:
        labels_dir = directed_laplacian_clustering(A, k=k, random_state=seed, alpha=alpha)
    except Exception:
        labels_dir = np.full(len(nodes), -1, dtype=int)

    return pd.DataFrame(
        {
            "node": nodes,
            "baseline_cluster": labels_base,
            "prime_cluster_nonprime": labels_prime_non,
            "prime_cluster_primecopy": labels_prime_prime,
            "directedlap_cluster": labels_dir,
            "infomap_cluster": labels_infomap,
        }
    )


def _directed_degree_preserving_rewire(
    edges: List[Tuple[str, str]],
    nswap_mult: int,
    seed: int,
) -> List[Tuple[str, str]]:
    """
    Degree-preserving rewiring for directed graphs.

    We use NetworkX directed_edge_swap if available; otherwise fall back to
    a directed configuration model + simplification.

    Returns rewired edge list (no self-loops, no multi-edges).
    """
    G, _ = _build_ordered_digraph(edges)
    rng = np.random.default_rng(seed)
    m = G.number_of_edges()
    nswap = max(1, nswap_mult * m)

    # Remove self-loops upfront
    G.remove_edges_from(list(nx.selfloop_edges(G)))

    # Preferred: directed_edge_swap
    try:
        from networkx.algorithms.swap import directed_edge_swap

        G2 = G.copy()
        directed_edge_swap(
            G2,
            nswap=nswap,
            max_tries=nswap * 50,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        # sanitize
        G2.remove_edges_from(list(nx.selfloop_edges(G2)))
        return list(G2.edges())
    except Exception:
        pass

    # Fallback: directed configuration model (preserves in/out degree in expectation),
    # then simplify to simple digraph.
    out_deg = [G.out_degree(n) for n in G.nodes()]
    in_deg = [G.in_degree(n) for n in G.nodes()]
    nodes = list(G.nodes())

    CM = nx.directed_configuration_model(
        out_deg, in_deg, seed=int(rng.integers(0, 2**31 - 1))
    )
    # CM nodes are 0..N-1; map back
    CM_simple = nx.DiGraph()
    for u, v in CM.edges():
        if u == v:
            continue
        CM_simple.add_edge(nodes[u], nodes[v])

    return list(CM_simple.edges())


def _transfer_ari_from_label_dfs(dfA: pd.DataFrame, dfB: pd.DataFrame) -> pd.DataFrame:
    M = dfA.merge(dfB, on="node", suffixes=("_a", "_b"))
    out = []
    for c in CLUSTER_COLS:
        ca, cb = f"{c}_a", f"{c}_b"
        if ca not in M.columns or cb not in M.columns:
            out.append({"method": c, "ari": np.nan, "n_overlap": len(M)})
            continue
        out.append(
            {
                "method": c,
                "ari": float(adjusted_rand_score(M[ca], M[cb])),
                "n_overlap": int(len(M)),
            }
        )
    return pd.DataFrame(out)


@dataclass
class TrialResult:
    trial: int
    method: str
    ari: float
    n_overlap: int


def run_rewire_control(
    edges_a_csv: Path,
    edges_b_csv: Path,
    labels_a_csv: Path | None,
    labels_b_csv: Path | None,
    k: int,
    alpha: float,
    seed: int,
    trials: int,
    nswap_mult: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Read real edges
    edges_a = _read_edges_csv(edges_a_csv)
    edges_b = _read_edges_csv(edges_b_csv)

    # Real ARI: either from provided label files or recompute from edges
    if labels_a_csv is not None and labels_b_csv is not None:
        real = transfer_ari_from_label_files(labels_a_csv, labels_b_csv)
    else:
        dfA = _run_all_methods_on_edges(edges_a, directed=True, k=k, alpha=alpha, seed=seed)
        dfB = _run_all_methods_on_edges(edges_b, directed=True, k=k, alpha=alpha, seed=seed)
        real = _transfer_ari_from_label_dfs(dfA, dfB)

    # Rewired trials
    rows: List[TrialResult] = []
    for t in range(trials):
        ea = _directed_degree_preserving_rewire(edges_a, nswap_mult=nswap_mult, seed=seed + 1000 + t)
        eb = _directed_degree_preserving_rewire(edges_b, nswap_mult=nswap_mult, seed=seed + 2000 + t)

        dfA = _run_all_methods_on_edges(ea, directed=True, k=k, alpha=alpha, seed=seed)
        dfB = _run_all_methods_on_edges(eb, directed=True, k=k, alpha=alpha, seed=seed)

        tmp = _transfer_ari_from_label_dfs(dfA, dfB)
        for _, r in tmp.iterrows():
            rows.append(TrialResult(t, r["method"], float(r["ari"]), int(r["n_overlap"])))

    rewired = pd.DataFrame([r.__dict__ for r in rows])

    # Summarize rewired mean/std
    summ = (
        rewired.groupby("method", as_index=False)
        .agg(
            rewired_mean=("ari", "mean"),
            rewired_std=("ari", "std"),
            n_trials=("trial", "nunique"),
            n_overlap=("n_overlap", "mean"),
        )
    )
    out = real.merge(summ, on="method", how="left")
    out["drop"] = out["ari"] - out["rewired_mean"]

    return out, rewired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges-a", required=True, type=Path, help="CSV with source,target for version A")
    ap.add_argument("--edges-b", required=True, type=Path, help="CSV with source,target for version B")
    ap.add_argument("--labels-a", type=Path, default=None, help="Optional labels CSV for version A (node + *_cluster cols)")
    ap.add_argument("--labels-b", type=Path, default=None, help="Optional labels CSV for version B (node + *_cluster cols)")
    ap.add_argument("--k", type=int, default=20, help="Fixed K for spectral methods")
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--nswap-mult", type=int, default=10, help="nswap = mult * |E|")
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-trials", type=Path, required=True)
    args = ap.parse_args()

    summary, trials = run_rewire_control(
        edges_a_csv=args.edges_a,
        edges_b_csv=args.edges_b,
        labels_a_csv=args.labels_a,
        labels_b_csv=args.labels_b,
        k=args.k,
        alpha=args.alpha,
        seed=args.seed,
        trials=args.trials,
        nswap_mult=args.nswap_mult,
    )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_summary, index=False)
    trials.to_csv(args.out_trials, index=False)

    print(f"[OK] wrote summary: {args.out_summary}")
    print(f"[OK] wrote trials: {args.out_trials}")

    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

