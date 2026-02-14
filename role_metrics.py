# prime_graphs/role_metrics.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Iterable, List

import numpy as np
import pandas as pd


@dataclass
class RoleMetrics:
    n_nodes: int
    role_consistency: float
    role_transition_entropy: float
    flow_edges: int
    flow_entropy: float
    flow_concentration_top1: float


def _entropy(p: np.ndarray, eps: float = 1e-12) -> float:
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def load_prime_labels(labels_csv: str) -> pd.DataFrame:
    """
    Load a labels file produced by run_compare/run_all_methods.
    Accepts either:
      - biological style: columns include gene + prime_cluster_nonprime + prime_cluster_primecopy
      - software style: columns include node + prime_cluster_nonprime + prime_cluster_primecopy
    Returns standardized columns: id, out_label, in_label
    """
    df = pd.read_csv(labels_csv)

    # pick id column
    for c in ["gene", "node", "id", "name", "path", "file"]:
        if c in df.columns:
            id_col = c
            break
    else:
        id_col = df.columns[0]

    if "prime_cluster_nonprime" not in df.columns or "prime_cluster_primecopy" not in df.columns:
        raise ValueError(
            f"{labels_csv} missing prime_cluster_nonprime and/or prime_cluster_primecopy. "
            f"cols={df.columns.tolist()}"
        )

    out = df[[id_col, "prime_cluster_nonprime", "prime_cluster_primecopy"]].copy()
    out = out.rename(
        columns={
            id_col: "id",
            "prime_cluster_nonprime": "out_label",
            "prime_cluster_primecopy": "in_label",
        }
    )

    # ensure integer-ish
    out["out_label"] = pd.to_numeric(out["out_label"], errors="coerce").astype("Int64")
    out["in_label"] = pd.to_numeric(out["in_label"], errors="coerce").astype("Int64")

    out = out.dropna(subset=["out_label", "in_label"])
    out["out_label"] = out["out_label"].astype(int)
    out["in_label"] = out["in_label"].astype(int)

    return out


def compute_role_consistency(labels: pd.DataFrame) -> float:
    """RC = fraction of nodes whose out_label == in_label."""
    if len(labels) == 0:
        return float("nan")
    return float((labels["out_label"].values == labels["in_label"].values).mean())


def compute_role_transition_entropy(labels: pd.DataFrame) -> float:
    """
    Computes mean conditional entropy H(in_label | out_label) averaged over out clusters,
    weighted by cluster size.
    """
    if len(labels) == 0:
        return float("nan")

    # contingency counts: out_label x in_label
    ct = pd.crosstab(labels["out_label"], labels["in_label"])
    out_sizes = ct.sum(axis=1).values.astype(float)
    total = out_sizes.sum()
    if total <= 0:
        return float("nan")

    ent = 0.0
    for i, out_lab in enumerate(ct.index):
        row = ct.loc[out_lab].values.astype(float)
        if row.sum() <= 0:
            continue
        p = row / row.sum()
        ent += (out_sizes[i] / total) * _entropy(p)
    return float(ent)


def compute_flow_graph(labels: pd.DataFrame) -> pd.DataFrame:
    """
    Flow graph edges:
      w_ab = number of nodes with out_label=a and in_label=b.
    Returns DataFrame with columns: out_label, in_label, weight
    """
    if len(labels) == 0:
        return pd.DataFrame(columns=["out_label", "in_label", "weight"])

    g = (
        labels.groupby(["out_label", "in_label"])
        .size()
        .reset_index(name="weight")
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )
    return g


def summarize_flow_graph(flow: pd.DataFrame) -> Tuple[int, float, float]:
    """
    Return:
      - flow_edges: number of nonzero block edges
      - flow_entropy: entropy over block-edge weights
      - flow_concentration_top1: top edge weight / total weight
    """
    if len(flow) == 0:
        return 0, float("nan"), float("nan")

    w = flow["weight"].values.astype(float)
    total = w.sum()
    p = w / total if total > 0 else w
    return int(len(flow)), _entropy(p), float(w.max() / total) if total > 0 else float("nan")


def compute_all_role_metrics(labels_csv: str, *, out_flow_csv: Optional[str] = None) -> Tuple[RoleMetrics, pd.DataFrame]:
    labels = load_prime_labels(labels_csv)

    rc = compute_role_consistency(labels)
    rte = compute_role_transition_entropy(labels)
    flow = compute_flow_graph(labels)
    flow_edges, flow_H, top1 = summarize_flow_graph(flow)

    if out_flow_csv is not None:
        flow.to_csv(out_flow_csv, index=False)

    return (
        RoleMetrics(
            n_nodes=int(len(labels)),
            role_consistency=rc,
            role_transition_entropy=rte,
            flow_edges=flow_edges,
            flow_entropy=flow_H,
            flow_concentration_top1=top1,
        ),
        flow,
    )

