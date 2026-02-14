# prime_graphs/analyze_roles.py
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from prime_graphs.role_metrics import compute_all_role_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="*_prime_vs_baselines.csv files")
    ap.add_argument("--outdir", default="role_analysis", help="output directory")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for lab_path in args.labels:
        p = Path(lab_path)
        tag = p.stem.replace("_prime_vs_baselines", "")
        flow_csv = outdir / f"{tag}_role_flow.csv"

        metrics, flow = compute_all_role_metrics(str(p), out_flow_csv=str(flow_csv))
        row = {
            "tag": tag,
            "labels_csv": str(p),
            "n_nodes": metrics.n_nodes,
            "role_consistency": metrics.role_consistency,
            "role_transition_entropy": metrics.role_transition_entropy,
            "flow_edges": metrics.flow_edges,
            "flow_entropy": metrics.flow_entropy,
            "flow_concentration_top1": metrics.flow_concentration_top1,
        }
        rows.append(row)
        print(f"[OK] {tag}: RC={metrics.role_consistency:.3f}  H(in|out)={metrics.role_transition_entropy:.3f}  "
              f"flow_edges={metrics.flow_edges}  flowH={metrics.flow_entropy:.3f}  top1={metrics.flow_concentration_top1:.3f}")

    summary = pd.DataFrame(rows).sort_values("tag")
    out_csv = outdir / "role_metrics_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"\nWrote: {out_csv}")


if __name__ == "__main__":
    main()

