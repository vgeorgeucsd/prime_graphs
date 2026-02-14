#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict

import pandas as pd
import networkx as nx
from sklearn.metrics import adjusted_rand_score

from prime_graphs.run_compare import run_all_methods


ID_CANDIDATES = ["gene", "node", "module", "name", "path", "file", "id"]


def _resolve_input(p: str, repo_root: Path) -> Path:
    pp = Path(p)
    if pp.is_absolute():
        return pp
    # interpret relative inputs as relative to repo root (NOT results dir)
    return (repo_root / pp).resolve()

def pick_id_col(df: pd.DataFrame) -> str:
    for c in ID_CANDIDATES:
        if c in df.columns:
            return c
    return df.columns[0]


def load_edges_csv(path: Path) -> List[Tuple[str, str]]:
    df = pd.read_csv(path)
    if not {"source", "target"} <= set(df.columns):
        raise ValueError(f"{path} must have columns source,target")
    return list(zip(df["source"].astype(str), df["target"].astype(str)))


def labels_path(prefix: str) -> str:
    return f"{prefix}_prime_vs_baselines.csv"


def run_methods_to_csv(
    edges: List[Tuple[str, str]],
    out_prefix: str,
    k: int,
    k_cap: int,
    directed: bool,
    match_k_to_infomap: bool,
    alpha: float,
    seed: int,
) -> None:
    run_all_methods(
        edges=edges,
        out_prefix=out_prefix,
        directed=directed,
        save_edges=True,
        match_k_to_infomap=match_k_to_infomap,
        k=k,
        k_cap=k_cap,
        alpha=alpha,
        seed=seed,
    )


def transfer_ari(labels_a: Path, labels_b: Path, cols: List[str]) -> pd.DataFrame:
    A = pd.read_csv(labels_a)
    B = pd.read_csv(labels_b)

    ida = pick_id_col(A)
    idb = pick_id_col(B)
    if ida != idb:
        B = B.rename(columns={idb: ida})

    keepA = [ida] + [c for c in cols if c in A.columns]
    keepB = [ida] + [c for c in cols if c in B.columns]
    A = A[keepA]
    B = B[keepB]

    M = A.merge(B, on=ida, suffixes=("_a", "_b"))
    out = []
    for c in cols:
        ca, cb = f"{c}_a", f"{c}_b"
        if ca not in M.columns or cb not in M.columns:
            out.append({"method": c, "ari": float("nan"), "n_overlap": len(M), "note": "missing_col"})
            continue
        ari = adjusted_rand_score(M[ca], M[cb])
        out.append({"method": c, "ari": float(ari), "n_overlap": len(M), "note": ""})
    return pd.DataFrame(out)


def to_digraph(edges: List[Tuple[str, str]]) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_edges_from(edges)
    return G


def degree_preserving_rewire_directed(G: nx.DiGraph, nswap: int, max_tries: int, seed: int):
    """
    Degree-preserving rewiring for a *simple* directed graph (DiGraph) using a robust swap loop.

    Swaps (u->v, x->y) into (u->y, x->v) while preserving in/out degrees.

    Constraints:
      - no self-loops
      - no parallel edges (still a simple DiGraph)
      - requires 4 distinct endpoints in the swap (common in directed swap nulls)

    Returns:
      H (rewired graph), swaps_done (int), tries (int)
    """
    import random

    H = G.copy()
    rng = random.Random(seed)

    # Work with a list for sampling; we'll refresh occasionally to reflect changes
    edges = list(H.edges())
    m = len(edges)
    if m < 2:
        return H, 0, 0

    swaps_done = 0
    tries = 0

    # Helper for fast existence checks
    has_edge = H.has_edge

    # Refresh edge list periodically so sampling reflects swaps
    refresh_every = max(5000, m)

    while swaps_done < nswap and tries < max_tries:
        tries += 1

        # sample two *distinct* edges
        (u, v) = edges[rng.randrange(m)]
        (x, y) = edges[rng.randrange(m)]
        if (u == x and v == y) or (u == x and v == y):
            continue

        # Require 4 distinct endpoints (avoid degenerate swaps that do nothing)
        if len({u, v, x, y}) < 4:
            continue

        # Proposed swapped edges
        a = (u, y)
        b = (x, v)

        # Avoid self-loops
        if a[0] == a[1] or b[0] == b[1]:
            continue

        # Avoid existing edges (parallel edges in simple DiGraph)
        if has_edge(*a) or has_edge(*b):
            continue

        # Also avoid creating the original edges again in the opposite selection
        # (not strictly necessary, but reduces trivial swaps)
        if a == (u, v) or b == (x, y):
            continue

        # Execute swap:
        # remove old edges, add new edges
        if not has_edge(u, v) or not has_edge(x, y):
            # edge list may be stale; skip
            continue

        H.remove_edge(u, v)
        H.remove_edge(x, y)
        H.add_edge(*a)
        H.add_edge(*b)

        swaps_done += 1

        # Occasionally refresh edge list
        if swaps_done % refresh_every == 0 or tries % refresh_every == 0:
            edges = list(H.edges())
            m = len(edges)
            if m < 2:
                break

    return H, swaps_done, tries


@dataclass
class DatasetSpec:
    name: str
    a_csv: Path
    b_csv: Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-mod", required=True)
    ap.add_argument("--b-mod", required=True)
    ap.add_argument("--a-file", required=True)
    ap.add_argument("--b-file", required=True)
    ap.add_argument("--tag-a", required=True)
    ap.add_argument("--tag-b", required=True)
    ap.add_argument("--results-dir", default="software_results")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--k-cap", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--match-k-to-infomap", action="store_true", help="default is False for software graphs")
    ap.add_argument("--rewire-control", action="store_true", help="run degree-preserving rewiring control")
    ap.add_argument("--n-rewired", type=int, default=10, help="number of rewired replicates")
    ap.add_argument("--rewire-mult", type=float, default=5.0, help="nswap = rewire_mult * |E|")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] results_dir={results_dir}")

    repo_root = Path(__file__).resolve().parents[2]  # <repo>/prime_graphs/software_benchmark/.. -> <repo>

    a_mod = _resolve_input(args.a_mod, repo_root)
    b_mod = _resolve_input(args.b_mod, repo_root)
    a_file = _resolve_input(args.a_file, repo_root)
    b_file = _resolve_input(args.b_file, repo_root)

    old_cwd = Path.cwd()
    os.chdir(results_dir)

    try:
        cols = [
            "baseline_cluster",
            "prime_cluster_nonprime",
            "prime_cluster_primecopy",
            "directedlap_cluster",
            "infomap_cluster",
        ]

        datasets = [
                DatasetSpec("mod", a_mod, b_mod),
                DatasetSpec("file", a_file, b_file),
                ]

        summary_rows: List[Dict] = []

        # ---- Original graphs ----
        for ds in datasets:
            edges_a = load_edges_csv(ds.a_csv)
            edges_b = load_edges_csv(ds.b_csv)

            pref_a = f"{args.tag_a}_{ds.name}"
            pref_b = f"{args.tag_b}_{ds.name}"

            print(f"[RUN] {pref_a} <- {ds.a_csv}")
            run_methods_to_csv(
                edges=edges_a,
                out_prefix=pref_a,
                k=args.k,
                k_cap=args.k_cap,
                directed=True,
                match_k_to_infomap=args.match_k_to_infomap,
                alpha=args.alpha,
                seed=args.seed,
            )

            print(f"[RUN] {pref_b} <- {ds.b_csv}")
            run_methods_to_csv(
                edges=edges_b,
                out_prefix=pref_b,
                k=args.k,
                k_cap=args.k_cap,
                directed=True,
                match_k_to_infomap=args.match_k_to_infomap,
                alpha=args.alpha,
                seed=args.seed,
            )

            df_xfer = transfer_ari(Path(labels_path(pref_a)), Path(labels_path(pref_b)), cols)
            df_xfer["dataset"] = ds.name
            df_xfer["condition"] = "original"
            df_xfer.to_csv(f"transfer_{args.tag_a}_{args.tag_b}_{ds.name}_original.csv", index=False)
            print(f"[OK] wrote transfer_{args.tag_a}_{args.tag_b}_{ds.name}_original.csv")

            for _, r in df_xfer.iterrows():
                summary_rows.append(r.to_dict())

        # ---- Rewiring control ----
        if args.rewire_control:
            for ds in datasets:
                edges_a = load_edges_csv(ds.a_csv)
                edges_b = load_edges_csv(ds.b_csv)

                Ga = to_digraph(edges_a)
                Gb = to_digraph(edges_b)

                nswap_a = int(args.rewire_mult * Ga.number_of_edges())
                nswap_b = int(args.rewire_mult * Gb.number_of_edges())
                max_tries_a = max(10 * nswap_a, 1000)
                max_tries_b = max(10 * nswap_b, 1000)

                for i in range(args.n_rewired):
                    ra, swaps_a, tries_a = degree_preserving_rewire_directed(
                        Ga, nswap=nswap_a, max_tries=max_tries_a, seed=args.seed + 1000 + i
                    )
                    rb, swaps_b, tries_b = degree_preserving_rewire_directed(
                        Gb, nswap=nswap_b, max_tries=max_tries_b, seed=args.seed + 2000 + i
                    )

                    print(f"[REWIRE] A swaps_done={swaps_a}/{nswap_a} tries={tries_a}")
                    print(f"[REWIRE] B swaps_done={swaps_b}/{nswap_b} tries={tries_b}")

                    pref_a = f"{args.tag_a}_{ds.name}_rew{i:02d}"
                    pref_b = f"{args.tag_b}_{ds.name}_rew{i:02d}"

                    run_methods_to_csv(
                        edges=list(ra.edges()),
                        out_prefix=pref_a,
                        k=args.k,
                        k_cap=args.k_cap,
                        directed=True,
                        match_k_to_infomap=args.match_k_to_infomap,
                        alpha=args.alpha,
                        seed=args.seed,
                    )
                    run_methods_to_csv(
                        edges=list(rb.edges()),
                        out_prefix=pref_b,
                        k=args.k,
                        k_cap=args.k_cap,
                        directed=True,
                        match_k_to_infomap=args.match_k_to_infomap,
                        alpha=args.alpha,
                        seed=args.seed,
                    )

                    df_xfer = transfer_ari(Path(labels_path(pref_a)), Path(labels_path(pref_b)), cols)
                    df_xfer["dataset"] = ds.name
                    df_xfer["condition"] = f"rewired_{i:02d}"
                    for _, r in df_xfer.iterrows():
                        summary_rows.append(r.to_dict())

            # summarize rewired vs original
            out = pd.DataFrame(summary_rows)
            out["method"] = out["method"].str.replace("_cluster", "", regex=False)
            out.to_csv(f"transfer_{args.tag_a}_{args.tag_b}_summary.csv", index=False)
            print(f"[OK] wrote transfer_{args.tag_a}_{args.tag_b}_summary.csv")

            # quick aggregate table
            agg = (
                out.groupby(["dataset", "condition", "method"], as_index=False)
                .agg(mean_ari=("ari", "mean"), n=("ari", "size"), mean_overlap=("n_overlap", "mean"))
            )
            agg.to_csv(f"transfer_{args.tag_a}_{args.tag_b}_agg.csv", index=False)
            print(f"[OK] wrote transfer_{args.tag_a}_{args.tag_b}_agg.csv")

        else:
            out = pd.DataFrame(summary_rows)
            out["method"] = out["method"].str.replace("_cluster", "", regex=False)
            out.to_csv(f"transfer_{args.tag_a}_{args.tag_b}_summary.csv", index=False)
            print(f"[OK] wrote transfer_{args.tag_a}_{args.tag_b}_summary.csv")

        print("[DONE] sklearn compare complete.")
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()

