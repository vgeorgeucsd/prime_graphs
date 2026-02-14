# grn_utils.py
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple, List, Set

import numpy as np
import pandas as pd
import requests
import networkx as nx
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from sklearn.cluster import KMeans
from infomap import Infomap


# -------------------------
# Caching / download
# -------------------------

def download_if_missing(url: str, dest: Path, force: bool = False, timeout: int = 60) -> Path:
    """
    Download url -> dest if missing, unless force=True.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest

    r = requests.get(url, stream=True, timeout=timeout)
    r.raise_for_status()

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return dest


# -------------------------
# Open Targets GraphQL
# -------------------------

def ot_graphql(endpoint: str, query: str, variables: dict, retries: int = 3) -> dict:
    payload = {"query": query, "variables": variables}
    for attempt in range(retries):
        r = requests.post(endpoint, json=payload, timeout=60)
        if r.status_code == 200:
            data = r.json()
            if "errors" in data:
                raise RuntimeError(f"GraphQL errors: {data['errors']}")
            return data["data"]
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GraphQL failed. status={r.status_code} body={r.text[:200]}")


def fetch_disease_genes_open_targets(
    endpoint: str,
    disease_id: str,
    top_n: int,
    cache_dir: Path,
    force: bool = False,
) -> pd.DataFrame:
    """
    Fetch disease-associated targets from Open Targets with caching.
    Cache key includes disease ID and top_n.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"opentargets_{disease_id}_top{top_n}.csv"
    if cache_file.exists() and not force:
        return pd.read_csv(cache_file)

    query = """
    query DiseaseTargets($diseaseId: String!, $index: Int!, $size: Int!) {
      disease(efoId: $diseaseId) {
        id
        name
        associatedTargets(page: { index: $index, size: $size }) {
          count
          rows {
            score
            target {
              id
              approvedSymbol
            }
          }
        }
      }
    }
    """

    size = 200
    index = 0
    rows = []
    while len(rows) < top_n:
        data = ot_graphql(endpoint, query, {"diseaseId": disease_id, "index": index, "size": size})
        dis = data.get("disease")
        if dis is None:
            # Fallback: if disease_id looks like MONDO_..., try resolving by name for known cases
            if str(disease_id).lower().startswith("mondo") and "epilep" in str(disease_id).lower():
                pass  # (optional)
            raise RuntimeError(f"No disease returned for id={disease_id}")
        block = dis["associatedTargets"]
        if not block["rows"]:
            break

        for item in block["rows"]:
            tgt = item["target"]
            sym = tgt.get("approvedSymbol")
            if sym:
                rows.append(
                    {
                        "gene": sym.upper(),
                        "targetId": tgt.get("id"),
                        "ot_score": float(item.get("score") or 0.0),
                    }
                )

        index += 1
        if index * size >= block["count"]:
            break

    df = (
        pd.DataFrame(rows)
        .drop_duplicates("gene")
        .sort_values("ot_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    df.to_csv(cache_file, index=False)
    return df


# -------------------------
# TRRUST loading (robust)
# -------------------------

def _looks_like_html_or_error(text: str) -> bool:
    t = text.strip().lower()
    return (
        t.startswith("<!doctype html")
        or t.startswith("<html")
        or "404" in t[:200]
        or "not found" in t[:200]
        or "access denied" in t[:200]
    )


def _try_parse_table(path: Path) -> pd.DataFrame:
    """
    Try multiple parsing strategies; return df if >=2 cols else raise.
    """
    # Strategy 1: tab-separated
    df = pd.read_csv(path, sep="\t", header=None, dtype=str)
    if df.shape[1] >= 2:
        return df

    # Strategy 2: auto-detect separator
    df = pd.read_csv(path, sep=None, engine="python", header=None, dtype=str)
    if df.shape[1] >= 2:
        return df

    # Strategy 3: whitespace-delimited
    df = pd.read_csv(path, delim_whitespace=True, header=None, dtype=str)
    if df.shape[1] >= 2:
        return df

    raise RuntimeError("Parsed <2 columns with all strategies")


def load_trrust(trrust_url: str, cache_dir: Path, force: bool = False) -> pd.DataFrame:
    """
    Load TRRUST v2 TSV with caching + robust parsing.
    If cache exists and not force, validate and parse it.
    Otherwise download from fallbacks.

    Output columns: TF, target (uppercased), duplicates removed.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / "trrust_rawdata.human.tsv"

    # Fallback URLs (first successful wins)
    urls = [
        # GitHub mirror (often stable)
        "https://raw.githubusercontent.com/TheFloatingString/Adage/master/trrust_rawdata.human.tsv",
        # whatever the caller passes
        trrust_url,
    ]

    def parse_and_clean(path: Path) -> pd.DataFrame:
        df_raw = _try_parse_table(path)
        if df_raw.shape[1] < 2:
            raise RuntimeError("TRRUST format unexpected (needs >=2 columns).")
        df_raw = df_raw.rename(columns={0: "TF", 1: "target"})
        df_raw["TF"] = df_raw["TF"].astype(str).str.upper()
        df_raw["target"] = df_raw["target"].astype(str).str.upper()
        return df_raw[["TF", "target"]].dropna().drop_duplicates()

    # Use cache if available and not forcing refresh
    if local_path.exists() and not force:
        head = local_path.read_text(errors="ignore")[:2000]
        if _looks_like_html_or_error(head):
            local_path.unlink(missing_ok=True)
        else:
            try:
                return parse_and_clean(local_path)
            except Exception:
                local_path.unlink(missing_ok=True)

    # Download attempts
    errors = []
    for url in urls:
        try:
            download_if_missing(url, local_path, force=True, timeout=60)
            head = local_path.read_text(errors="ignore")[:2000]
            if _looks_like_html_or_error(head):
                raise RuntimeError("Downloaded content looks like HTML/error page")
            return parse_and_clean(local_path)
        except Exception as e:
            errors.append((url, repr(e)))
            local_path.unlink(missing_ok=True)
            continue

    msg = ["TRRUST download/parse failed for all sources:"]
    msg += [f"  - {u}: {err}" for u, err in errors]
    msg += [f"Expected cache path: {local_path}"]
    msg += ["Suggestion: manually download TRRUST rawdata and place it at that path."]
    raise RuntimeError("\n".join(msg))


# -------------------------
# Graph building
# -------------------------

def build_tf_target_grn(
    trrust: pd.DataFrame,
    target_genes: set[str],
    edge_limit: Optional[int] = None
) -> nx.DiGraph:
    """
    Build directed TF->target graph restricted to targets in target_genes.
    """
    sub = trrust[trrust["target"].isin(target_genes)].copy()
    if edge_limit is not None and edge_limit > 0:
        sub = sub.head(edge_limit)

    G = nx.DiGraph()
    G.add_edges_from(zip(sub["TF"], sub["target"]))
    G.remove_nodes_from([n for n in list(G.nodes()) if G.degree(n) == 0])
    return G


def adjacency_csr(G: nx.DiGraph, nodes: list[str]) -> sp.csr_matrix:
    """
    Sparse adjacency matrix for directed graph; A[i,j]=1 if nodes[i] -> nodes[j].
    """
    idx = {n: i for i, n in enumerate(nodes)}
    rows, cols = [], []
    for u, v in G.edges():
        if u in idx and v in idx:
            rows.append(idx[u])
            cols.append(idx[v])
    data = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(nodes), len(nodes)), dtype=np.float32)


def digraph_from_sparse_adjacency(A: sp.csr_matrix, nodes: list[str]) -> nx.DiGraph:
    """
    Build a NetworkX DiGraph from a sparse adjacency matrix A where A[i,j]=1 means i->j.
    """
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    A = A.tocoo()
    edges = [(nodes[i], nodes[j]) for i, j in zip(A.row, A.col)]
    G.add_edges_from(edges)
    return G


# -------------------------
# Laplacians + clustering
# -------------------------

def combinatorial_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    D = sp.diags(deg, format="csr")
    return D - A


def spectral_embed_from_laplacian_old(L: sp.csr_matrix, k: int) -> np.ndarray:
    """
    Return spectral embedding matrix X (n x (k-1)):
      - compute k smallest eigenvectors
      - drop the first trivial eigenvector
    """
    n = L.shape[0]
    k = max(2, min(k, n - 1))
    vals, vecs = spla.eigsh(L, k=k, which="SM")
    order = np.argsort(vals)
    vecs = vecs[:, order]
    X = vecs[:, 1:k] if k > 2 else vecs[:, 1:2]
    return X

def spectral_embed_from_laplacian(L: sp.csr_matrix, k: int) -> np.ndarray:
    """
    Return spectral embedding matrix X (n x (k-1)):
      - compute k smallest eigenvectors
      - drop the first trivial eigenvector

    Robust version:
      - ARPACK with larger NCV + more iters
      - fallback to LOBPCG if ARPACK doesn't converge
      - final fallback: reduce k until it works
    """
    n = L.shape[0]
    k = max(2, min(k, n - 1))

    # Ensure symmetric CSR (eigsh assumes symmetric)
    L = L.tocsr()

    # helper to sort and slice
    def _embed(vals, vecs, k_use):
        order = np.argsort(vals)
        vecs = vecs[:, order]
        X = vecs[:, 1:k_use] if k_use > 2 else vecs[:, 1:2]
        return X

    # try a few k values if needed
    for k_use in [k, max(2, k - 2), max(2, k - 5), 10, 6, 4, 3, 2]:
        if k_use >= n:
            continue

        try:
            # bigger subspace helps convergence
            ncv = min(n, max(2 * k_use + 1, 50))
            vals, vecs = spla.eigsh(
                L, k=k_use, which="SM",
                ncv=ncv,
                maxiter=200000,
                tol=1e-6,
            )
            return _embed(vals, vecs, k_use)

        except Exception:
            # fallback to LOBPCG
            try:
                import numpy as np
                import scipy.sparse as sp
                from scipy.sparse.linalg import lobpcg

                # LOBPCG needs an initial block of vectors
                X0 = np.random.RandomState(0).normal(size=(n, k_use)).astype(float)

                # Small diagonal shift helps PSD issues
                shift = 1e-8
                Ls = L + shift * sp.eye(n, format="csr")

                vals, vecs = lobpcg(Ls, X0, largest=False, maxiter=2000, tol=1e-6)
                # lobpcg can return unsorted / with NaNs if it fails partially
                if np.isnan(vals).any() or np.isnan(vecs).any():
                    raise RuntimeError("LOBPCG returned NaNs")
                return _embed(vals, vecs, k_use)
            except Exception:
                continue

    raise RuntimeError("Spectral embedding failed to converge for any tested k.")


def kmeans_labels(X: np.ndarray, k: int, random_state: int) -> np.ndarray:
    if np.isnan(X).any():
        raise ValueError("NaNs found in spectral embedding.")
    km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    labels = km.fit_predict(X)
    if np.isnan(labels).any():
        raise ValueError("NaNs found in cluster labels.")
    return labels


def baseline_symmetrize_clustering(A_dir: sp.csr_matrix, k: int, random_state: int) -> np.ndarray:
    """
    Baseline heuristic: symmetrize adjacency, then spectral clustering.
    """
    A_und = (A_dir + A_dir.T).tocsr()
    if A_und.nnz > 0:
        A_und.data[:] = 1.0
    A_und.setdiag(0.0)
    A_und.eliminate_zeros()
    L = combinatorial_laplacian(A_und)
    X = spectral_embed_from_laplacian(L, k)
    return kmeans_labels(X, k, random_state)


def prime_graph_adjacency_old(A_dir: sp.csr_matrix) -> sp.csr_matrix:
    """
    Your construction:
      B = A + I
      A' = [[0, B],
            [B^T, 0]]
    """
    n = A_dir.shape[0]
    B = A_dir + sp.eye(n, format="csr", dtype=A_dir.dtype)
    Z = sp.csr_matrix((n, n), dtype=A_dir.dtype)
    top = sp.hstack([Z, B], format="csr")
    bot = sp.hstack([B.T, Z], format="csr")
    return sp.vstack([top, bot], format="csr")

def prime_graph_adjacency_new_old(A_dir: sp.csr_matrix, self_loop_weight: float = 1.0) -> sp.csr_matrix:
    """
    Prime (bipartite lift) adjacency:

      B = A + ε I
      A' = [[0, B],
            [B^T, 0]]

    ε = self_loop_weight controls the coupling between each node and its copy.
      - ε=1.0 is your current behavior (strong glue).
      - ε=0.0 removes the glue; roles can separate.
      - small ε (e.g. 0.01–0.2) gives a "soft" glue.

    NOTE: if your A is unweighted/binary, ε should be comparable to edge weights (~1).
    """
    n = A_dir.shape[0]

    # ensure CSR
    A_dir = A_dir.tocsr()

    if self_loop_weight == 0.0:
        B = A_dir
    else:
        B = A_dir + (self_loop_weight * sp.eye(n, format="csr", dtype=A_dir.dtype))

    Z = sp.csr_matrix((n, n), dtype=A_dir.dtype)
    top = sp.hstack([Z, B], format="csr")
    bot = sp.hstack([B.T, Z], format="csr")
    return sp.vstack([top, bot], format="csr")


def prime_graph_clustering_old(A_dir: sp.csr_matrix, k: int, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spectral clustering on prime graph Laplacian.
    Returns:
      labels_nonprime (original nodes)
      labels_primecopy (prime nodes)
    """
    A_prime = prime_graph_adjacency(A_dir)
    L_prime = combinatorial_laplacian(A_prime)
    X = spectral_embed_from_laplacian(L_prime, k)
    labels_all = kmeans_labels(X, k, random_state)
    n = A_dir.shape[0]
    return labels_all[:n], labels_all[n:]


def prime_graph_clustering_new_old(
    A_dir: sp.csr_matrix,
    k: int,
    random_state: int,
    self_loop_weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spectral clustering on Prime lift Laplacian.

    Returns:
      labels_nonprime (original nodes)
      labels_primecopy (prime nodes)
    """
    A_prime = prime_graph_adjacency(A_dir, self_loop_weight=self_loop_weight)
    L_prime = combinatorial_laplacian(A_prime)
    X = spectral_embed_from_laplacian(L_prime, k)
    labels_all = kmeans_labels(X, k, random_state)
    n = A_dir.shape[0]
    return labels_all[:n], labels_all[n:]

def prime_graph_adjacency(
    A_dir: sp.csr_matrix,
    eps: float = 1.0,
    self_loop_weight: float = 1.0,
) -> sp.csr_matrix:
    """
    Parameterized prime graph construction.

    Let A be the (directed) adjacency on n original nodes.

    Build B = eps * A + self_loop_weight * I

    Then the (2n x 2n) undirected "prime graph" adjacency is:
        A' = [[0, B],
              [B^T, 0]]
    """
    n = A_dir.shape[0]
    eps = float(eps)
    self_loop_weight = float(self_loop_weight)

    # Ensure CSR
    A_dir = A_dir.tocsr()

    B = eps * A_dir + self_loop_weight * sp.eye(n, format="csr", dtype=A_dir.dtype)

    Z = sp.csr_matrix((n, n), dtype=A_dir.dtype)
    top = sp.hstack([Z, B], format="csr")
    bot = sp.hstack([B.T, Z], format="csr")
    return sp.vstack([top, bot], format="csr")


def prime_graph_clustering_new_new_old(
    A_dir: sp.csr_matrix,
    k: int,
    random_state: int,
    eps: float = 1.0,
    self_loop_weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spectral clustering on the parameterized prime graph Laplacian.

    Returns:
      labels_nonprime (original nodes, size n)
      labels_primecopy (prime-copy nodes, size n)
    """
    A_prime = prime_graph_adjacency(A_dir, eps=eps, self_loop_weight=self_loop_weight)
    L_prime = combinatorial_laplacian(A_prime)

    X = spectral_embed_from_laplacian(L_prime, k)
    labels_all = kmeans_labels(X, k, random_state)

    n = A_dir.shape[0]
    return labels_all[:n], labels_all[n:]

def prime_graph_clustering(
    A_dir: sp.csr_matrix,
    k: int,
    random_state: int,
    eps: float = 1.0,
    self_loop_weight: float = 1.0,
    return_embedding: bool = False,
    return_X: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Spectral clustering on the parameterized prime graph Laplacian.

    Prime construction:
      B = eps * A + self_loop_weight * I
      A' = [[0, B],
            [B^T, 0]]

    Compute Laplacian L' = D' - A', take k smallest eigenvectors,
    drop the trivial first one, and k-means cluster rows.

    Returns (default):
      labels_nonprime (original nodes, size n)
      labels_primecopy (prime-copy nodes, size n)

    If return_embedding=True or return_X=True:
      also returns the embedding X (shape: (2n, k-1))
    """
    # keep backward compatibility with two spellings
    want_X = bool(return_embedding or return_X)

    A_prime = prime_graph_adjacency(A_dir, eps=eps, self_loop_weight=self_loop_weight)
    L_prime = combinatorial_laplacian(A_prime)

    # X is (2n x (k-1))
    X = spectral_embed_from_laplacian(L_prime, k)
    labels_all = kmeans_labels(X, k, random_state)

    n = A_dir.shape[0]
    labels_non = labels_all[:n]
    labels_copy = labels_all[n:]

    if want_X:
        return labels_non, labels_copy, X
    return labels_non, labels_copy

def directed_chung_laplacian(A_dir: sp.csr_matrix, alpha: float = 0.85) -> sp.csr_matrix:
    """
    Practical Chung-style directed Laplacian:
      - P = D_out^{-1} A
      - compute stationary pi of teleport-augmented chain
      - symmetrize in pi-inner-product
    """
    n = A_dir.shape[0]
    out_deg = np.asarray(A_dir.sum(axis=1)).ravel()
    out_deg[out_deg == 0] = 1.0
    Dinv = sp.diags(1.0 / out_deg, format="csr")
    P = Dinv @ A_dir

    def step(x: np.ndarray) -> np.ndarray:
        y = alpha * (P.T @ x)
        y += (1 - alpha) * (x.sum() / n) * np.ones(n, dtype=np.float64)
        return y

    x = np.ones(n, dtype=np.float64) / n
    for _ in range(200):
        x_next = step(x)
        x_next = x_next / x_next.sum()
        if np.linalg.norm(x_next - x, 1) < 1e-12:
            break
        x = x_next

    pi = np.maximum(x, 1e-15)
    Pi_sqrt = sp.diags(np.sqrt(pi), format="csr")
    Pi_invsqrt = sp.diags(1.0 / np.sqrt(pi), format="csr")

    P_sparse = alpha * P
    M = (Pi_sqrt @ P_sparse @ Pi_invsqrt).tocsr()
    S = (M + M.T) * 0.5

    u = np.sqrt(pi).reshape(-1, 1)
    v = (1.0 / np.sqrt(pi)).reshape(-1, 1)
    scale = (1 - alpha) / n
    T = scale * (u @ v.T)
    T_sym = 0.5 * (T + T.T)
    S = S + sp.csr_matrix(T_sym.astype(np.float32))

    I = sp.eye(n, format="csr", dtype=np.float32)
    return I - S


def directed_laplacian_clustering(A_dir: sp.csr_matrix, k: int, random_state: int, alpha: float = 0.85) -> np.ndarray:
    L = directed_chung_laplacian(A_dir, alpha=alpha)
    X = spectral_embed_from_laplacian(L, k)
    return kmeans_labels(X, k, random_state)


# -------------------------
# Infomap
# -------------------------

def infomap_clustering(G: nx.DiGraph) -> np.ndarray:
    """
    Run Infomap on a directed graph.
    Returns labels aligned with list(G.nodes()).
    """
    im = Infomap("--directed --silent")
    node_list = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_list)}

    for i in range(len(node_list)):
        im.add_node(i)
    for u, v in G.edges():
        im.add_link(node_index[u], node_index[v])

    im.run()

    labels = np.zeros(len(node_list), dtype=int)
    for node in im.nodes:
        labels[node.node_id] = node.module_id

    if np.isnan(labels).any():
        raise ValueError("NaNs found in Infomap labels.")
    return labels


# -------------------------
# Smoke-test synthetic data
# -------------------------

def make_sbm_directed(
    n: int = 200,
    gs: int = 90,
    p1: float = 0.25,
    p2: float = 0.20,
    p_between: float = 0.05,
    seed: int = 7,
) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    x = rng.permutation(n)
    g1 = x[:gs]
    g2 = x[gs:]

    A = np.zeros((n, n), dtype=np.float32)
    A[np.ix_(g1, g1)] = (rng.random((gs, gs)) < p1).astype(np.float32)
    A[np.ix_(g2, g2)] = (rng.random((n - gs, n - gs)) < p2).astype(np.float32)
    A[np.ix_(g1, g2)] = (rng.random((gs, n - gs)) < p_between).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    return sp.csr_matrix(A)


# -------------------------
# TF/target node sets from TRRUST
# -------------------------

def infer_tf_nodes_from_trrust(trrust: pd.DataFrame) -> Set[str]:
    """
    TF nodes are those that appear in the TF column of TRRUST.
    """
    return set(trrust["TF"].astype(str).str.upper().unique())

def resolve_disease_id_by_name(name: str, cache_dir: str = "cache", force: bool = False) -> str:
    """
    Resolve an Open Targets disease ID by text search (fallback when MONDO ID lookup fails).
    """
    import json, os, requests
    from pathlib import Path

    cache_path = Path(cache_dir) / f"ot_disease_search_{name.replace(' ','_').lower()}.json"
    if cache_path.exists() and not force:
        data = json.loads(cache_path.read_text())
    else:
        query = """
        query DiseaseSearch($q: String!) {
          search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 10}) {
            hits {
              id
              name
              entity
              score
            }
          }
        }
        """
        r = requests.post(
            "https://api.platform.opentargets.org/api/v4/graphql",
            json={"query": query, "variables": {"q": name}},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data))

    hits = data.get("data", {}).get("search", {}).get("hits", [])
    # keep only disease hits
    hits = [h for h in hits if h.get("entity") == "disease"]
    if not hits:
        raise RuntimeError(f"No disease search hits for '{name}'")

    # best hit
    best = hits[0]
    return best["id"]

