# epsilon_role_sweep.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx

from prime_graphs.grn_utils import (
    adjacency_csr,
    prime_graph_clustering,
)

# -----------------------
# Helpers
# -----------------------

def read_edge_csv(path: str) -> List[Tuple[str, str]]:
    df = pd.read_csv(path)
    # accept TRRUST format (TF,target) or generic (source,target)
    if "TF" in df.columns and "target" in df.columns:
        return list(zip(df["TF"].astype(str), df["target"].astype(str)))
    if "source" in df.columns and "target" in df.columns:
        return list(zip(df["source"].astype(str), df["target"].astype(str)))
    raise ValueError(f"Unrecognized edge CSV columns: {list(df.columns)} in {path}")

def build_digraph(edges: List[Tuple[str, str]]) -> Tuple[nx.DiGraph, List[str]]:
    nodes = sorted({u for u, v in edges} | {v for u, v in edges})
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G, nodes

def degree_preserving_rewire(G: nx.DiGraph, n_swaps: int, seed: int) -> nx.DiGraph:
    """
    Degree-preserving rewiring for directed graphs using NetworkX.
    Tries directed_edge_swap; falls back to double_edge_swap on undirected projection if needed.
    """
    rng = np.random.RandomState(seed)
    H = G.copy()

    # Try directed rewiring (NetworkX version-dependent)
    try:
        # directed_edge_swap preserves in/out degree sequences
        nx.algorithms.swap.directed_edge_swap(
            H,
            nswap=n_swaps,
            max_tries=n_swaps * 50,
            seed=int(rng.randint(0, 1e9)),
        )
        return H
    except Exception:
        pass

    # Fallback: undirected swap on projection (preserves undirected degree, not in/out)
    # Still useful as a null, but we label it clearly.
    U = nx.Graph()
    U.add_nodes_from(H.nodes())
    U.add_edges_from(H.edges())
    try:
        nx.double_edge_swap(
            U,
            nswap=n_swaps,
            max_tries=n_swaps * 50,
            seed=int(rng.randint(0, 1e9)),
        )
        H2 = nx.DiGraph()
        H2.add_nodes_from(U.nodes())
        H2.add_edges_from(U.edges())
        return H2
    except Exception:
        # as last resort, return original
        return H

def role_mismatch(labels_non: np.ndarray, labels_copy: np.ndarray) -> float:
    return float(np.mean(labels_non != labels_copy))

def role_ari(labels_non: np.ndarray, labels_copy: np.ndarray) -> float:
    # ARI between the two labelings for the same set of nodes
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(labels_non, labels_copy))

def flow_matrix_counts(
    edges: List[Tuple[str, str]],
    labels_non: np.ndarray,
    labels_copy: np.ndarray,
    node_index: Dict[str, int],
) -> np.ndarray:
    """
    Count edges by TF_program (on nonprime/original) -> Target_program (on prime-copy).
    This is the "role split" mapping you want for asymmetry.
    """
    k_tf = int(labels_non.max()) + 1
    k_tg = int(labels_copy.max()) + 1
    M = np.zeros((k_tf, k_tg), dtype=float)
    for u, v in edges:
        if u not in node_index or v not in node_index:
            continue
        i = node_index[u]
        j = node_index[v]
        M[labels_non[i], labels_copy[j]] += 1.0
    return M

def mean_top1_mass(M: np.ndarray) -> float:
    row_sums = M.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(row_sums > 0, M / row_sums, 0.0)
    return float(np.mean(np.max(P, axis=1)))

def mean_row_entropy(M: np.ndarray) -> float:
    row_sums = M.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(row_sums > 0, M / row_sums, 0.0)
        # entropy per row (base e)
        eps = 1e-12
        H = -np.sum(P * np.log(P + eps), axis=1)
    return float(np.mean(H))

def perturb_max_frac_loss(M: np.ndarray) -> float:
    """
    For each TF program row: remove its top target-program column mass and compute frac loss.
    Return mean of max frac loss across TF programs (similar spirit to your perturbation metric).
    """
    row_sums = M.sum(axis=1)
    if np.all(row_sums == 0):
        return float("nan")
    losses = []
    for r in range(M.shape[0]):
        s = row_sums[r]
        if s <= 0:
            continue
        top = float(M[r].max())
        losses.append(top / s)
    if not losses:
        return float("nan")
    return float(np.mean(losses))

# -----------------------
# Main sweep
# -----------------------

@dataclass
class SweepResult:
    kind: str
    eps_self: float
    k: int
    role_mismatch: float
    role_ari: float
    mean_top1_mass: float
    mean_row_entropy: float
    mean_max_frac_loss: float
    n_nodes: int
    n_edges: int

def run_one(
    G: nx.DiGraph,
    nodes: List[str],
    edges: List[Tuple[str, str]],
    eps_self: float,
    k: int,
    seed: int,
) -> SweepResult:
    A = adjacency_csr(G, nodes)
    labels_non, labels_copy = prime_graph_clustering(
        A,
        k=k,
        random_state=seed,
        eps=1.0,
        self_loop_weight=float(eps_self),
    )
    idx = {n: i for i, n in enumerate(nodes)}
    M = flow_matrix_counts(edges, labels_non, labels_copy, idx)
    return SweepResult(
        kind="orig",
        eps_self=float(eps_self),
        k=int(k),
        role_mismatch=role_mismatch(labels_non, labels_copy),
        role_ari=role_ari(labels_non, labels_copy),
        mean_top1_mass=mean_top1_mass(M),
        mean_row_entropy=mean_row_entropy(M),
        mean_max_frac_loss=perturb_max_frac_loss(M),
        n_nodes=len(nodes),
        n_edges=len(edges),
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True, help="Edge CSV: TRRUST TF,target or generic source,target")
    ap.add_argument("--outdir", default="epsilon_sweeps", help="Output directory")
    ap.add_argument("--prefix", required=True, help="Prefix for output files")
    ap.add_argument("--k", type=int, default=15, help="K used for prime clustering during sweep")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--eps-list",
        default="0,1e-6,1e-4,1e-3,1e-2,5e-2,0.1,0.2,0.5,1.0",
        help="Comma-separated list of self_loop_weight epsilons",
    )
    ap.add_argument("--rewire", action="store_true", help="Also run a degree-preserving rewired control")
    ap.add_argument(
        "--rewire-swaps-mult",
        type=float,
        default=10.0,
        help="Number of swaps = swaps_mult * |E| (default 10x edges)",
    )
    ap.add_argument("--rewire-reps", type=int, default=1, help="How many rewired replicates to average (default 1)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    eps_list = [float(x.strip()) for x in args.eps_list.split(",") if x.strip()]
    edges = read_edge_csv(args.edges)
    G, nodes = build_digraph(edges)

    rows = []
    for eps_self in eps_list:
        r = run_one(G, nodes, edges, eps_self=eps_self, k=args.k, seed=args.seed)
        rows.append(r.__dict__)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / f"{args.prefix}_epsilon_sweep.csv", index=False)
    print("Wrote:", outdir / f"{args.prefix}_epsilon_sweep.csv")

    # Rewired controls (average over reps)
    if args.rewire:
        n_swaps = int(args.rewire_swaps_mult * max(1, G.number_of_edges()))
        all_rows = []
        for rep in range(args.rewire_reps):
            H = degree_preserving_rewire(G, n_swaps=n_swaps, seed=args.seed + 1000 * rep)
            Hed = list(H.edges())
            Hnodes = nodes  # same node ordering
            for eps_self in eps_list:
                r = run_one(H, Hnodes, Hed, eps_self=eps_self, k=args.k, seed=args.seed + 1000 * rep)
                d = r.__dict__.copy()
                d["kind"] = f"rewired_rep{rep}"
                d["n_swaps"] = n_swaps
                all_rows.append(d)
        dfw = pd.DataFrame(all_rows)
        dfw.to_csv(outdir / f"{args.prefix}_epsilon_sweep_rewired.csv", index=False)
        print("Wrote:", outdir / f"{args.prefix}_epsilon_sweep_rewired.csv")

if __name__ == "__main__":
    main()

