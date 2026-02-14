# run_compare.py
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import networkx as nx

# Robust import: works both as module and as script.
try:
    from .grn_utils import (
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
except ImportError:
    # Fallback when running as a script from the same folder.
    from grn_utils import (  # type: ignore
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

# This is now just a fallback; grn_utils.load_trrust may have its own mirror list too.
TRRUST_TSV_URL = "https://raw.githubusercontent.com/TheFloatingString/Adage/master/trrust_rawdata.human.tsv"


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def safe_ari(a: np.ndarray, b: np.ndarray) -> float:
    """ARI requires same length arrays; helper for clarity."""
    return float(adjusted_rand_score(a, b))


def ari_on_subset(labels_a: np.ndarray, labels_b: np.ndarray, mask: np.ndarray) -> float:
    """Compute ARI restricted to a node subset mask. If subset too small, return NaN."""
    idx = np.where(mask)[0]
    if len(idx) < 10:
        return float("nan")
    return float(adjusted_rand_score(labels_a[idx], labels_b[idx]))


def _prime_cluster_with_optional_embedding(
    A,
    k: int,
    random_state: int,
    self_loop_weight: float,
    eps: float | None = None,
):
    """
    Calls prime_graph_clustering and *optionally* retrieves the prime embedding.

    We support three possibilities without breaking existing implementations:
      1) prime_graph_clustering(...)-> (labels_non, labels_copy)
      2) prime_graph_clustering(..., return_embedding=True)-> (labels_non, labels_copy, X)
      3) prime_graph_clustering(..., return_X=True)-> (labels_non, labels_copy, X)

    Returns:
      labels_non, labels_copy, X_or_None
    """
    kwargs = dict(k=k, random_state=random_state, self_loop_weight=self_loop_weight)
    if eps is not None:
        kwargs["eps"] = eps

    # Try return_embedding=True
    try:
        out = prime_graph_clustering(A, **kwargs, return_embedding=True)
        if isinstance(out, tuple) and len(out) == 3:
            return out[0], out[1], out[2]
        # If it didn't return 3-tuple, fall through.
    except TypeError:
        pass

    # Try return_X=True
    try:
        out = prime_graph_clustering(A, **kwargs, return_X=True)
        if isinstance(out, tuple) and len(out) == 3:
            return out[0], out[1], out[2]
    except TypeError:
        pass

    # Default: no embedding
    labels_non, labels_copy = prime_graph_clustering(A, **kwargs)
    return labels_non, labels_copy, None


def smoke_test(k: int, seed: int, alpha: float, match_k: bool, k_cap: int,
              prime_self_loop_weight: float = 1.0, prime_eps: float | None = None) -> None:
    print("SMOKE TEST: synthetic directed SBM (no downloads).")
    A = make_sbm_directed(seed=seed)
    n = A.shape[0]
    nodes = [f"v{i}" for i in range(n)]

    if A.nnz == 0:
        fail("graph has no edges (A.nnz == 0)")
    G_smoke = digraph_from_sparse_adjacency(A, nodes)
    if G_smoke.number_of_edges() == 0:
        fail("graph has edges check failed: NetworkX graph has 0 edges")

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
    labels_prime_non, labels_prime_prime, _X = _prime_cluster_with_optional_embedding(
        A,
        k=k_used,
        random_state=seed,
        self_loop_weight=prime_self_loop_weight,
        eps=prime_eps,
    )
    labels_dir = directed_laplacian_clustering(A, k=k_used, random_state=seed, alpha=alpha)

    for name, arr in [
        ("baseline labels", labels_base),
        ("prime nonprime labels", labels_prime_non),
        ("prime primecopy labels", labels_prime_prime),
        ("directed laplacian labels", labels_dir),
        ("infomap labels", labels_infomap),
    ]:
        if np.isnan(arr).any():
            fail(f"no NaNs check failed: found NaNs in {name}")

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
    out["gene"] = out["node"]
    out["prime_self_loop_weight"] = prime_self_loop_weight
    if prime_eps is not None:
        out["prime_eps"] = prime_eps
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
    ap.add_argument("--out-prefix", default="pd", help="Prefix for output files (e.g., pd, ad, als)")

    # Prime parameters (safe defaults)
    ap.add_argument("--prime-self-loop-weight", type=float, default=1.0,
                    help="Self-loop weight used inside prime construction (default=1.0)")
    ap.add_argument("--prime-eps", type=float, default=None,
                    help="Optional eps forwarded to prime_graph_clustering (if supported)")
    ap.add_argument("--save-prime-embedding", action="store_true",
                    help="Save prime embedding to <out_prefix>_prime_embedding.npy (requires prime_graph_clustering support)")

    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    match_k = not args.no_match_k

    if args.smoke:
        smoke_test(
            k=args.k,
            seed=args.seed,
            alpha=args.alpha,
            match_k=match_k,
            k_cap=args.k_cap,
            prime_self_loop_weight=args.prime_self_loop_weight,
            prime_eps=args.prime_eps,
        )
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

    labels_prime_non, labels_prime_prime, X_prime = _prime_cluster_with_optional_embedding(
        A,
        k=k_used,
        random_state=args.seed,
        self_loop_weight=args.prime_self_loop_weight,
        eps=args.prime_eps,
    )

    if args.save_prime_embedding:
        if X_prime is None:
            print(
                "[WARN] --save-prime-embedding requested, but prime_graph_clustering did not return an embedding.\n"
                "       To enable this, update grn_utils.prime_graph_clustering to accept return_embedding=True\n"
                "       and return (labels_non, labels_copy, X) where X is the (2n x (k-1)) embedding.\n"
                "       (This script will still run without it.)"
            )
        else:
            emb_out = f"{args.out_prefix}_prime_embedding.npy"
            np.save(emb_out, X_prime)
            print(f"Saved prime embedding: {emb_out}  shape={X_prime.shape}")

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
    print(f"ARI_all(prime(nonprime) vs baseline): {safe_ari(labels_base, labels_prime_non):.3f}")
    print(f"ARI_all(directedLap vs baseline):     {safe_ari(labels_base, labels_dir):.3f}")
    print(f"ARI_all(infomap vs baseline):         {safe_ari(labels_base, labels_infomap):.3f}")
    print(f"ARI_all(prime(nonprime) vs infomap):  {safe_ari(labels_prime_non, labels_infomap):.3f}")
    print(f"ARI_all(directedLap vs infomap):      {safe_ari(labels_dir, labels_infomap):.3f}")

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
        "node": nodes,
        "gene": nodes,
        "is_tf": tf_mask.astype(int),
        "baseline_cluster": labels_base,
        "prime_cluster_nonprime": labels_prime_non,
        "prime_cluster_primecopy": labels_prime_prime,
        "directedlap_cluster": labels_dir,
        "infomap_cluster": labels_infomap,
    }).merge(pd_df[["gene", "ot_score", "targetId"]], left_on="node", right_on="gene", how="left")

    labels_out = f"{args.out_prefix}_prime_vs_baselines.csv"
    out.to_csv(labels_out, index=False)
    print(f"Saved: {labels_out}")


def run_all_methods(
    edges,
    out_prefix: str,
    directed: bool = True,
    save_edges: bool = True,
    k: int = 15,
    k_cap: int = 30,
    match_k_to_infomap: bool = True,
    alpha: float = 0.85,
    seed: int = 7,
    require_infomap_multimodule: bool = True,
    infomap_on_undirected: bool = True,
    prime_self_loop_weight: float = 1.0,
    prime_eps: float = 1.0,
    k_prime_cap: int = 10,
):
    """
    Run all clustering methods on a provided edge list.

    Software-benchmark-friendly:
      - No OpenTargets
      - No TRRUST
      - Just a graph from edges

    Notes:
      - Infomap often returns 1 module for dependency/import graphs (very connected or near-chain).
        If require_infomap_multimodule=False, we keep going and set infomap labels to all zeros.
      - infomap_on_undirected=True runs Infomap on an undirected view (often more stable for imports).

    Prime-specific notes:
      - prime_eps / prime_self_loop_weight are forwarded to prime_graph_clustering
      - k_prime is decoupled from k_used to reduce solver pain in the prime embedding
    """
    import numpy as np
    import pandas as pd
    import networkx as nx

    nodes = sorted({u for u, v in edges} | {v for u, v in edges})
    if len(nodes) < 2:
        raise ValueError("Need at least 2 nodes.")
    if len(edges) < 1:
        raise ValueError("Need at least 1 edge.")

    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)

    if G.number_of_edges() == 0:
        raise ValueError("Graph has 0 edges.")

    if save_edges:
        edge_df = pd.DataFrame(list(G.edges()), columns=["source", "target"])
        edge_df.to_csv(f"{out_prefix}_filtered_edges.csv", index=False)
        print(f"Saved edge list: {out_prefix}_filtered_edges.csv")

    A = adjacency_csr(G, nodes)

    # ---- Infomap ----
    G_inf = G
    if infomap_on_undirected:
        G_inf = nx.Graph()
        G_inf.add_nodes_from(nodes)
        G_inf.add_edges_from(G.edges())

    labels_infomap = infomap_clustering(G_inf)
    infomap_modules = len(set(labels_infomap.tolist()))

    if infomap_modules <= 1:
        msg = f"Infomap produced <=1 module (modules={infomap_modules})."
        if require_infomap_multimodule:
            raise RuntimeError(msg)
        print("[WARN]", msg, "Continuing with infomap labels all zeros.")
        labels_infomap = np.zeros(len(nodes), dtype=int)
        infomap_modules = 1

    k_used = k
    if match_k_to_infomap and infomap_modules > 1:
        k_used = max(2, min(infomap_modules, k_cap))
        print(f"Infomap modules: {infomap_modules} -> using K={k_used} (cap={k_cap})")
    else:
        print(f"Using fixed K={k_used} for spectral methods")

    labels_base = baseline_symmetrize_clustering(A, k=k_used, random_state=seed)

    k_prime = min(k_used, k_prime_cap)
    labels_prime_non, labels_prime_prime, _X = _prime_cluster_with_optional_embedding(
        A,
        k=k_prime,
        random_state=seed,
        self_loop_weight=prime_self_loop_weight,
        eps=prime_eps,
    )

    try:
        labels_dir = directed_laplacian_clustering(A, k=k_used, random_state=seed, alpha=alpha)
    except Exception as e:
        print("[WARN] directedlap failed:", repr(e))
        labels_dir = np.zeros(len(nodes), dtype=int)

    out = pd.DataFrame({
        "node": nodes,
        "baseline_cluster": labels_base,
        "prime_cluster_nonprime": labels_prime_non,
        "prime_cluster_primecopy": labels_prime_prime,
        "directedlap_cluster": labels_dir,
        "infomap_cluster": labels_infomap,
    })

    out["gene"] = out["node"]
    out["prime_self_loop_weight"] = prime_self_loop_weight
    out["prime_eps"] = prime_eps
    out["k_used"] = k_used
    out["k_prime"] = k_prime

    out.to_csv(f"{out_prefix}_prime_vs_baselines.csv", index=False)
    print(f"Saved: {out_prefix}_prime_vs_baselines.csv")
    return out


if __name__ == "__main__":
    main()

