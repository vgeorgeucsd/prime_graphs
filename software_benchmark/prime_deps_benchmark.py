#!/usr/bin/env python3
"""
Build dependency graphs from depsdev_fetch outputs and run:
- baseline clustering (Louvain on undirected projection)
- infomap clustering (directed igraph infomap if available; fallback to Louvain)
- prime role-split clustering (src/dst node copies + Louvain)

Then compute:
- flow matrix metrics (mean_top1_mass, mean_row_entropy)
- hub-normalized flow variants (weights divided by target indegree)

Outputs per (pkg,version):
  results/<pkg>/<ver>/labels.csv
  results/<pkg>/<ver>/flow_summary.csv
  results/<pkg>/<ver>/flow_edges_top.csv
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import pandas as pd
import networkx as nx

try:
    import igraph as ig
except Exception:
    ig = None

try:
    # python-louvain package name is "community"
    import community as community_louvain
except Exception as e:
    raise RuntimeError("Please install python-louvain (pip install python-louvain).") from e


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_depsdev_graph(path: str) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Parse deps.dev dependencies JSON in a tolerant way.

    We try to extract nodes and edges; if schema shifts, you can adjust here.
    """
    import json
    with open(path, "r") as f:
        data = json.load(f)

    nodes: List[str] = []
    edges: List[Tuple[str, str]] = []

    # Common patterns: "nodes" list, "edges" list with indices.
    if "nodes" in data and "edges" in data:
        for n in data["nodes"]:
            # Try several likely keys
            if isinstance(n, dict):
                key = (
                    n.get("versionKey")
                    or n.get("packageKey")
                    or n.get("name")
                    or n.get("purl")
                )
                if key is None:
                    key = str(n)
            else:
                key = str(n)
            nodes.append(key)

        # edges may be dicts with from/to indices or names
        for e in data["edges"]:
            if isinstance(e, dict):
                frm = e.get("fromNode") or e.get("from") or e.get("fromIndex")
                to = e.get("toNode") or e.get("to") or e.get("toIndex")
                if isinstance(frm, int) and isinstance(to, int):
                    edges.append((nodes[frm], nodes[to]))
                else:
                    if frm is not None and to is not None:
                        edges.append((str(frm), str(to)))
            elif isinstance(e, (list, tuple)) and len(e) >= 2:
                a, b = e[0], e[1]
                if isinstance(a, int) and isinstance(b, int):
                    edges.append((nodes[a], nodes[b]))
                else:
                    edges.append((str(a), str(b)))

    # Fallback: sometimes deps are nested under "dependencies"
    if not nodes or not edges:
        # Try: data["dependencies"] as adjacency
        deps = data.get("dependencies")
        if isinstance(deps, dict):
            nodes = list(deps.keys())
            for u, vs in deps.items():
                if isinstance(vs, list):
                    for v in vs:
                        edges.append((u, str(v)))

    # Dedup
    nodes = list(dict.fromkeys(nodes))
    edges = list({(u, v) for (u, v) in edges if u != v})

    if not nodes:
        # derive nodes from edges
        s = set()
        for u, v in edges:
            s.add(u); s.add(v)
        nodes = sorted(s)

    return nodes, edges


def louvain_partition_undirected(G: nx.Graph) -> Dict[str, int]:
    part = community_louvain.best_partition(G)
    # Ensure contiguous IDs
    uniq = {c for c in part.values()}
    remap = {c: i for i, c in enumerate(sorted(uniq))}
    return {n: remap[c] for n, c in part.items()}


def baseline_clustering(nodes: List[str], edges: List[Tuple[str, str]]) -> Dict[str, int]:
    UG = nx.Graph()
    UG.add_nodes_from(nodes)
    UG.add_edges_from({tuple(sorted((u, v))) for u, v in edges})
    return louvain_partition_undirected(UG)


def infomap_clustering(nodes: List[str], edges: List[Tuple[str, str]]) -> Dict[str, int]:
    if ig is None:
        # fallback
        return baseline_clustering(nodes, edges)

    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(directed=True)
    g.add_vertices(len(nodes))
    g.add_edges([(idx[u], idx[v]) for u, v in edges if u in idx and v in idx])
    comm = g.community_infomap()
    mem = comm.membership
    return {n: int(mem[idx[n]]) for n in nodes}


def prime_role_split(nodes: List[str], edges: List[Tuple[str, str]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Role-split: each node gets a src-copy and dst-copy.
    We build an undirected bipartite graph between src and dst via edges u_src -- v_dst,
    then Louvain. Output: (src_labels, dst_labels).
    """
    B = nx.Graph()
    src = [f"S::{n}" for n in nodes]
    dst = [f"T::{n}" for n in nodes]
    B.add_nodes_from(src, bipartite=0)
    B.add_nodes_from(dst, bipartite=1)

    for u, v in edges:
        if u in nodes and v in nodes:
            B.add_edge(f"S::{u}", f"T::{v}")

    part = louvain_partition_undirected(B)

    src_lab = {n: part.get(f"S::{n}", -1) for n in nodes}
    dst_lab = {n: part.get(f"T::{n}", -1) for n in nodes}
    return src_lab, dst_lab


@dataclass
class FlowSummary:
    mean_top1_mass: float
    mean_row_entropy: float
    top_pair: str
    top_pair_mass: float


def row_entropy(p: List[float]) -> float:
    # entropy in nats
    e = 0.0
    for x in p:
        if x > 0:
            e -= x * math.log(x)
    return e


def compute_flow(edges: List[Tuple[str, str]],
                 src_labels: Dict[str, int],
                 dst_labels: Dict[str, int],
                 hubnorm: bool = False) -> Tuple[pd.DataFrame, FlowSummary, pd.DataFrame]:
    """
    Build flow matrix counts from src_cluster -> dst_cluster.
    If hubnorm=True, each edge weight is 1/indegree(dst_node) (hub-normalization).
    """
    indeg: Dict[str, int] = {}
    for u, v in edges:
        indeg[v] = indeg.get(v, 0) + 1

    rows = []
    for u, v in edges:
        a = src_labels.get(u, -1)
        b = dst_labels.get(v, -1)
        if a < 0 or b < 0:
            continue
        w = 1.0
        if hubnorm:
            w = 1.0 / max(indeg.get(v, 1), 1)
        rows.append((a, b, w))

    if not rows:
        mat = pd.DataFrame(columns=["src_cluster", "dst_cluster", "mass"])
        summ = FlowSummary(float("nan"), float("nan"), "NA", float("nan"))
        top = pd.DataFrame(columns=["src_cluster", "dst_cluster", "mass"])
        return mat, summ, top

    df = pd.DataFrame(rows, columns=["src_cluster", "dst_cluster", "mass"])
    mat = df.groupby(["src_cluster", "dst_cluster"], as_index=False)["mass"].sum()

    # Per-row normalization
    totals = mat.groupby("src_cluster")["mass"].transform("sum")
    mat["row_frac"] = mat["mass"] / totals

    # Summaries
    top1 = mat.sort_values(["src_cluster", "row_frac"], ascending=[True, False]).groupby("src_cluster").head(1)
    mean_top1 = float(top1["row_frac"].mean())

    ent = []
    for sc, sub in mat.groupby("src_cluster"):
        ent.append(row_entropy(sub["row_frac"].tolist()))
    mean_ent = float(sum(ent) / len(ent))

    # Global top pair
    gtop = mat.sort_values("mass", ascending=False).head(1).iloc[0]
    top_pair = f"{int(gtop['src_cluster'])}->{int(gtop['dst_cluster'])}"
    top_mass = float(gtop["mass"])

    summ = FlowSummary(mean_top1, mean_ent, top_pair, top_mass)

    top_edges = mat.sort_values("mass", ascending=False).head(50)[["src_cluster", "dst_cluster", "mass"]].copy()

    return mat, summ, top_edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default="data", help="Input from depsdev_fetch.py")
    ap.add_argument("--outdir", default="results", help="Output directory")
    ap.add_argument("--packages", required=True, help="Comma-separated packages (must exist under datadir)")
    ap.add_argument("--versions", default="all", help="all | comma-separated versions (applied to all packages)")
    args = ap.parse_args()

    pkgs = [p.strip() for p in args.packages.split(",") if p.strip()]
    vers_arg = args.versions

    for pkg in pkgs:
        pkg_dir = os.path.join(args.datadir, pkg)
        if not os.path.isdir(pkg_dir):
            raise RuntimeError(f"Missing {pkg_dir}. Did you run depsdev_fetch.py?")

        if vers_arg == "all":
            versions = sorted(os.listdir(pkg_dir))
        else:
            versions = [v.strip() for v in vers_arg.split(",") if v.strip()]

        for ver in versions:
            gpath = os.path.join(pkg_dir, ver, "graph.json")
            if not os.path.exists(gpath):
                print(f"[skip] missing {gpath}")
                continue

            nodes, edges = load_depsdev_graph(gpath)
            print(f"[{pkg}@{ver}] nodes={len(nodes)} edges={len(edges)}")

            base = baseline_clustering(nodes, edges)
            info = infomap_clustering(nodes, edges)
            src_p, dst_p = prime_role_split(nodes, edges)

            outp = os.path.join(args.outdir, pkg, ver)
            ensure_dir(outp)

            # labels table
            lab = pd.DataFrame({
                "node": nodes,
                "baseline_cluster": [base.get(n, -1) for n in nodes],
                "infomap_cluster": [info.get(n, -1) for n in nodes],
                "prime_src_cluster": [src_p.get(n, -1) for n in nodes],
                "prime_dst_cluster": [dst_p.get(n, -1) for n in nodes],
            })
            lab.to_csv(os.path.join(outp, "labels.csv"), index=False)

            # Flow summaries for each method
            summaries = []
            for method in ["baseline", "infomap", "prime_role_split"]:
                if method == "baseline":
                    src_lab = base
                    dst_lab = base
                elif method == "infomap":
                    src_lab = info
                    dst_lab = info
                else:
                    src_lab = src_p
                    dst_lab = dst_p

                mat, summ, top = compute_flow(edges, src_lab, dst_lab, hubnorm=False)
                mat_h, summ_h, top_h = compute_flow(edges, src_lab, dst_lab, hubnorm=True)

                # Save tops
                top.to_csv(os.path.join(outp, f"flow_{method}_top.csv"), index=False)
                top_h.to_csv(os.path.join(outp, f"flow_{method}_hubnorm_top.csv"), index=False)

                summaries.append({
                    "package": pkg,
                    "version": ver,
                    "method": method,
                    "n_nodes": len(nodes),
                    "n_edges": len(edges),
                    "mean_top1_mass": summ.mean_top1_mass,
                    "mean_row_entropy": summ.mean_row_entropy,
                    "top_pair": summ.top_pair,
                    "top_pair_mass": summ.top_pair_mass,
                    "hubnorm_mean_top1_mass": summ_h.mean_top1_mass,
                    "hubnorm_mean_row_entropy": summ_h.mean_row_entropy,
                    "hubnorm_top_pair": summ_h.top_pair,
                    "hubnorm_top_pair_mass": summ_h.top_pair_mass,
                })

            pd.DataFrame(summaries).to_csv(os.path.join(outp, "flow_summary.csv"), index=False)

    print(f"Done. Wrote results under: {args.outdir}/<pkg>/<ver>/")


if __name__ == "__main__":
    main()

