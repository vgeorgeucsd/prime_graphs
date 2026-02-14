import pandas as pd
from pathlib import Path

PAIR_DIR = Path("software/results/software_results/vignette_sklearn10_mod_eps0/pairs")

pairs = [(1,2),(3,2),(0,2),(7,9),(2,9)]
for a,b in pairs:
    edges_path = PAIR_DIR / f"pair_{a}_to_{b}_edges.csv"
    prov_path  = PAIR_DIR / f"pair_{a}_to_{b}_providers.csv"
    cons_path  = PAIR_DIR / f"pair_{a}_to_{b}_consumers.csv"
    out_path   = PAIR_DIR / f"pair_{a}_to_{b}_vignette_packet.csv"

    E = pd.read_csv(edges_path)
    P = pd.read_csv(prov_path) if prov_path.exists() else pd.DataFrame(columns=["source","edge_count"])
    C = pd.read_csv(cons_path) if cons_path.exists() else pd.DataFrame(columns=["target","edge_count"])

    # Keep top edges (they’re mostly count==1 in imports graphs, but still useful)
    E = E.head(50).copy()

    # Add provider/consumer “hotness” as annotation
    prov_map = dict(zip(P.get("source",[]), P.get("edge_count",[])))
    cons_map = dict(zip(C.get("target",[]), C.get("edge_count",[])))
    if len(E):
        E["source_pair_degree"] = E["source"].map(prov_map).fillna(0).astype(int)
        E["target_pair_degree"] = E["target"].map(cons_map).fillna(0).astype(int)

        # Optional: simple “tag” fields that are handy for narrative
        E["source_pkg"] = E["source"].str.split(".").str[:2].str.join(".")
        E["target_pkg"] = E["target"].str.split(".").str[:2].str.join(".")
    else:
        E = pd.DataFrame(columns=["source","target","count","source_pair_degree","target_pair_degree","source_pkg","target_pkg"])

    E.to_csv(out_path, index=False)
    print("Wrote", out_path, "rows=", len(E))

