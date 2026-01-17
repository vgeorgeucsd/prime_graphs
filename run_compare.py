# run_compare.py
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import networkx as nx

from grn_utils import (
    fetch_disease_genes_open_targets,
    load_trrust,
    build_tf_target_grn,
    adjacency_csr,
    digraph_from_sparse_adjacency,
    baseline_symmetrize_clustering,
    prime_graph_clustering,
    directed_laplacian_clustering,
    infomap_clustering,
    make_sbm_directed,
    infer_tf_nodes_from_trrust,
)


# Defaults / endpoints
OPEN_TARGETS_GQL = "https://api.platform.opentargets.org/api/v4/graphql"
# PD_MONDO_ID = "MONDO_0005180"

# This is now just a fallback; grn_utils.load_trrust has its own mirror list too.
TRRUST_TSV_URL = "https://raw.githubusercontent.com/TheFloatingString/Adage/master/trrust_rawdata.human.tsv"


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def safe_ari(a: np.ndarray, b: np.ndarray) -> float:
    """
    ARI requires same length arrays; helper for clarity.
    """
    return float(adjusted_rand_score(a, b))


def ari_on_subset(labels_a: np.ndarray, labels_b: np.ndarray, mask: np.ndarray) -> float:
    """
    Compute ARI restricted to a node subset mask.
    If subset too small or degenerate, return NaN.
    """
    idx = np.where(mask)[0]
    if len(idx) < 10:
        return float("nan")
    return float(adjusted_rand_score(labels_a[idx], labels_b[idx]))


def smoke_test(k: int, seed: int, alpha: float, match_k: bool, k_cap: int) -> None:
    print("SMOKE TEST: synthetic directed SBM (no downloads).")
    A = make_sbm_directed(seed=seed)
    n = A.shape[0]
    nodes = [f"v{i}" for i in range(n)]

    # Assertions requested
    if A.nnz == 0:
        fail("graph has no edges (A.nnz == 0)")
    G_smoke = digraph_from_sparse_adjacency(A, nodes)
    if G_smoke.number_of_edges() == 0:
        fail("graph has edges check failed: NetworkX graph has 0 edges")

    # Infomap first so we can optionally match K
    print("Running Infomap (directed) on smoke graph...")
    labels_infomap = infomap_clustering(G_smoke)

    n_modules = len(set(labels_infomap.tolist()))
    if n_modules <= 1:
        fail(f"Infomap produced <=1 module (modules={n_modules})")

    k_used = k
    if match_k:
        k_used = max(2, min(n_modules, k_cap))
        print(f"Infomap modules: {n_modules} -> using K={k_used} (capped at {k_cap}) for spectral methods")

    labels_base = baseline_symmetrize_clustering(A, k=k_used, random_state=seed)
    labels_prime_non, labels_prime_prime = prime_graph_clustering(A, k=k_used, random_state=seed)
    labels_dir = directed_laplacian_clustering(A, k=k_used, random_state=seed, alpha=alpha)

    # "no NaNs" checks
    for name, arr in [
        ("baseline labels", labels_base),
        ("prime nonprime labels", labels_prime_non),
        ("prime primecopy labels", labels_prime_prime),
        ("directed laplacian labels", labels_dir),
        ("infomap labels", labels_infomap),
    ]:
        if np.isnan(arr).any():
            fail(f"no NaNs check failed: found NaNs in {name}")

    # Report ARI
    print("Agreement (ARI):")
    print("  prime(nonprime) vs baseline:", safe_ari(labels_base, labels_prime_non))
    print("  directedLap vs baseline:    ", safe_ari(labels_base, labels_dir))
    print("  infomap vs baseline:        ", safe_ari(labels_base, labels_infomap))
    print("  prime(nonprime) vs infomap: ", safe_ari(labels_prime_non, labels_infomap))
    print("  directedLap vs infomap:     ", safe_ari(labels_dir, labels_infomap))

    out = pd.DataFrame({
        "node": nodes,
        "baseline_cluster": labels_base,
        "prime_cluster_nonprime": labels_prime_non,
        "prime_cluster_primecopy": labels_prime_prime,
        "directedlap_cluster": labels_dir,
        "infomap_cluster": labels_infomap,
    })
    out.to_csv("smoke_clusters.csv", index=False)
    print("Saved: smoke_clusters.csv")
    print("[OK] Smoke test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache", help="Directory for cached downloads/results")
    ap.add_argument("--force-refresh", action="store_true", help="Redownload/recache TRRUST + OpenTargets")
    ap.add_argument("--smoke", action="store_true", help="Smoke test: no downloads, run on synthetic graph")
    ap.add_argument("--small", action="store_true", help="Small real-data run")
    ap.add_argument("--top", type=int, default=400, help="Top-N disease genes from Open Targets")
    ap.add_argument("--edge-limit", type=int, default=0, help="Optional limit on filtered TRRUST edges (0=none)")
    ap.add_argument("--k", type=int, default=6, help="Default K for spectral methods (if not matching Infomap)")
    ap.add_argument("--k-cap", type=int, default=30, help="Cap for matched K when using Infomap module count")
    ap.add_argument("--no-match-k", action="store_true", help="Do NOT match spectral K to Infomap module count")
    ap.add_argument("--alpha", type=float, default=0.85, help="Teleport alpha for directed Laplacian")
    ap.add_argument("--seed", type=int, default=7, help="Random seed")
    ap.add_argument("--save-edges", action="store_true", help="Save filtered TF->target edge list used in the run")
    ap.add_argument("--disease-id", default="MONDO_0005180", help="Open Targets disease ID (e.g., MONDO_0005180 for PD)")
    ap.add_argument("--out-prefix", default="pd",help="Prefix for output files (e.g., pd, ad, als)")


    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    match_k = not args.no_match_k

    if args.smoke:
        smoke_test(k=args.k, seed=args.seed, alpha=args.alpha, match_k=match_k, k_cap=args.k_cap)
        return

    # small mode adjustments
    top_n = args.top
    edge_limit = None if args.edge_limit == 0 else args.edge_limit
    if args.small:
        top_n = min(top_n, 120)
        if edge_limit is None:
            edge_limit = 5000
        print(f"SMALL MODE: top_n={top_n}, edge_limit={edge_limit}")

    print("1) Fetch disease genes (Open Targets) with caching...")
    pd_df = fetch_disease_genes_open_targets(
        endpoint=OPEN_TARGETS_GQL,
        disease_id=args.disease_id,
        top_n=top_n,
        cache_dir=cache_dir,
        force=args.force_refresh,
    )
    target_genes = set(pd_df["gene"])
    print(f"   Targets: {len(target_genes)}")

    print("2) Load TRRUST (cached download)...")
    trrust = load_trrust(TRRUST_TSV_URL, cache_dir=cache_dir, force=args.force_refresh)
    print(f"   TRRUST rows: {len(trrust):,}")

    # TF node set (for TF-only ARI)
    tf_nodes_all = infer_tf_nodes_from_trrust(trrust)

    print("3) Build TF->target GRN restricted to disease targets...")
    G = build_tf_target_grn(trrust, target_genes, edge_limit=edge_limit)
    nodes = sorted(G.nodes())
    print(f"   Nodes: {len(nodes):,}   Edges: {G.number_of_edges():,}")

    if G.number_of_edges() == 0:
        fail("Graph has 0 edges after filtering. Increase --top or remove --small/--edge-limit.")
    if len(nodes) < 50:
        fail("Graph too small (<50 nodes). Increase --top or remove --small/--edge-limit.")
    if args.save_edges:
        edges_out = f"{args.out_prefix}_trrust_filtered_edges.csv"
        # Save as TF,target with consistent names
        edge_df = pd.DataFrame(list(G.edges()), columns=["TF", "target"])
        edge_df.to_csv(edges_out, index=False)
        print(f"Saved filtered edge list: {edges_out}")


    # Build adjacency for spectral methods
    A = adjacency_csr(G, nodes)

    # Build ordered graph for Infomap so labels align with `nodes`
    G_ordered = nx.DiGraph()
    G_ordered.add_nodes_from(nodes)
    G_ordered.add_edges_from(G.edges())
    if list(G_ordered.nodes()) != nodes:
        fail("Internal error: G_ordered node order mismatch.")

    print("4) Run clustering methods (baseline, prime, directed Laplacian, Infomap)...")

    # Infomap first so we can optionally match K
    labels_infomap = infomap_clustering(G_ordered)
    infomap_modules = len(set(labels_infomap.tolist()))
    if infomap_modules <= 1:
        fail(f"Infomap produced <=1 module (modules={infomap_modules}). Consider larger network or different data.")

    k_used = args.k
    if match_k:
        k_used = max(2, min(infomap_modules, args.k_cap))
        print(f"Infomap modules: {infomap_modules} -> using K={k_used} (capped at {args.k_cap}) for spectral methods")
    else:
        print(f"Infomap modules: {infomap_modules} -> using fixed K={k_used} for spectral methods")

    labels_base = baseline_symmetrize_clustering(A, k=k_used, random_state=args.seed)
    labels_prime_non, labels_prime_prime = prime_graph_clustering(A, k=k_used, random_state=args.seed)
    labels_dir = directed_laplacian_clustering(A, k=k_used, random_state=args.seed, alpha=args.alpha)

    # NaN safety
    for name, arr in [
        ("baseline labels", labels_base),
        ("prime nonprime labels", labels_prime_non),
        ("prime primecopy labels", labels_prime_prime),
        ("directedlap labels", labels_dir),
        ("infomap labels", labels_infomap),
    ]:
        if np.isnan(arr).any():
            fail(f"NaNs found in {name}")

    # Subset masks
    node_arr = np.array(nodes, dtype=object)
    tf_mask = np.array([n in tf_nodes_all for n in node_arr], dtype=bool)
    target_mask = ~tf_mask

    print("5) Compare clusterings (ARI)...")
    # All nodes
    print(f"ARI_all(prime(nonprime) vs baseline): {safe_ari(labels_base, labels_prime_non):.3f}")
    print(f"ARI_all(directedLap vs baseline):     {safe_ari(labels_base, labels_dir):.3f}")
    print(f"ARI_all(infomap vs baseline):         {safe_ari(labels_base, labels_infomap):.3f}")
    print(f"ARI_all(prime(nonprime) vs infomap):  {safe_ari(labels_prime_non, labels_infomap):.3f}")
    print(f"ARI_all(directedLap vs infomap):      {safe_ari(labels_dir, labels_infomap):.3f}")

    # TF-only and target-only ARI (often more interpretable in GRNs)
    print("\nARI_TF_only (subset):")
    print(f"  prime vs baseline:   {ari_on_subset(labels_base, labels_prime_non, tf_mask):.3f}")
    print(f"  directed vs baseline:{ari_on_subset(labels_base, labels_dir, tf_mask):.3f}")
    print(f"  infomap vs baseline: {ari_on_subset(labels_base, labels_infomap, tf_mask):.3f}")
    print(f"  prime vs infomap:    {ari_on_subset(labels_prime_non, labels_infomap, tf_mask):.3f}")

    print("\nARI_target_only (subset):")
    print(f"  prime vs baseline:   {ari_on_subset(labels_base, labels_prime_non, target_mask):.3f}")
    print(f"  directed vs baseline:{ari_on_subset(labels_base, labels_dir, target_mask):.3f}")
    print(f"  infomap vs baseline: {ari_on_subset(labels_base, labels_infomap, target_mask):.3f}")
    print(f"  prime vs infomap:    {ari_on_subset(labels_prime_non, labels_infomap, target_mask):.3f}")

    # Save results
    out = pd.DataFrame({
        "gene": nodes,
        "is_tf": tf_mask.astype(int),
        "baseline_cluster": labels_base,
        "prime_cluster_nonprime": labels_prime_non,
        "prime_cluster_primecopy": labels_prime_prime,
        "directedlap_cluster": labels_dir,
        "infomap_cluster": labels_infomap,
    }).merge(pd_df[["gene", "ot_score", "targetId"]], on="gene", how="left")

    labels_out = f"{args.out_prefix}_prime_vs_baselines.csv"
    out.to_csv(labels_out, index=False)
    print(f"Saved: {labels_out}")
    # out.to_csv("pd_prime_vs_baselines.csv", index=False)
    # print("\nSaved: pd_prime_vs_baselines.csv")


if __name__ == "__main__":
    main()

