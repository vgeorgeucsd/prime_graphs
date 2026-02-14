#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx

from prime_graphs.run_compare import run_all_methods


def load_edges(path: Path):
    df = pd.read_csv(path)
    if not {"source", "target"} <= set(df.columns):
        raise ValueError(f"{path} needs source,target columns")
    return list(zip(df["source"].astype(str), df["target"].astype(str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True, help="*_filtered_edges.csv (source,target)")
    ap.add_argument("--prefix", required=True, help="output prefix (written under --outdir)")
    ap.add_argument("--outdir", default="software_results", help="output directory")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--k-cap", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--eps",
        default="1.0,0.2,0.1,0.05,0.02,0.01,0.0",
        help="comma list of eps values",
    )
    ap.add_argument("--k-prime-cap", type=int, default=10, help="cap K used for prime eigen solve (stability)")
    ap.add_argument("--self-loop-weight", type=float, default=1.0, help="prime self-loop weight (epsilon control)")

    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    edges = load_edges(Path(args.edges))
    eps_list = [float(x.strip()) for x in args.eps.split(",") if x.strip()]

    for eps in eps_list:
        tag = f"{args.prefix}_eps{eps:g}".replace(".", "p")
        out_prefix = str(outdir / tag)
        print(f"\n[RUN] {tag} (eps={eps})")
        try:
            run_all_methods(
                edges=edges,
                out_prefix=out_prefix,
                directed=True,
                save_edges=False,          # already have edges
                k=args.k,
                k_cap=args.k_cap,
                match_k_to_infomap=False,  # keep comparable across eps
                alpha=0.85,
                seed=args.seed,
                require_infomap_multimodule=False,
                infomap_on_undirected=True,
                prime_self_loop_weight=args.self_loop_weight,
                prime_eps=eps,
                k_prime_cap=args.k_prime_cap,
            )
        except Exception as e:
            print(f"[FAIL] {tag} eps={eps}: {repr(e)}")
            continue

    print("\n[OK] wrote eps sweep under:", outdir)


if __name__ == "__main__":
    main()

