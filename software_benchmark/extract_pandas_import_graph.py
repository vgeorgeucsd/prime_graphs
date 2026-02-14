#!/usr/bin/env python3
"""Extract pandas internal import graphs from a local pandas checkout.

Outputs:
- module-level edge list: source_module,target_module
- file-level edge list: source_file,target_file

We intentionally avoid dynamic import; we statically parse Python AST imports.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Set, Tuple

import pandas as pd

TEST_PAT = re.compile(r"(^pandas\.tests(\.|$)|\.tests(\.|$)|\._testing(\.|$))")


def is_test_module(mod: str) -> bool:
    return bool(TEST_PAT.search(mod))


def path_to_module(repo_root: Path, py_path: Path) -> str:
    """
    Convert <repo_root>/pandas/foo/bar.py -> pandas.foo.bar
    Convert <repo_root>/pandas/foo/__init__.py -> pandas.foo
    """
    rel = py_path.relative_to(repo_root).as_posix()
    if not rel.startswith("pandas/"):
        return ""
    rel = rel[:-3]  # strip .py
    if rel.endswith("/__init__"):
        rel = rel[: -len("/__init__")]
    return rel.replace("/", ".")


def discover_python_files(repo_root: Path) -> List[Path]:
    pandas_pkg = repo_root / "pandas"
    if not pandas_pkg.exists():
        raise FileNotFoundError(f"Could not find pandas/ under repo root: {repo_root}")
    files = []
    for p in pandas_pkg.rglob("*.py"):
        # skip generated / vendored artifacts if any
        if "__pycache__" in p.parts:
            continue
        files.append(p)
    return sorted(files)


def iter_imports_from_file(py_path: Path) -> Iterator[str]:
    """
    Yield imported module strings from a python file using AST.
    Includes both 'import x.y' and 'from x.y import z' (as x.y).
    """
    try:
        txt = py_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return

    try:
        tree = ast.parse(txt)
    except SyntaxError:
        return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name:
                    yield a.name
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                # ignore relative-only from . import x (module None)
                yield node.module


def normalize_to_internal_pandas_module(import_mod: str) -> Optional[str]:
    """
    Keep only imports that refer to pandas internal modules.
    - pandas.xxx -> keep
    - pandas -> keep
    - pandas._libs.tslibs -> keep

    Drop:
    - numpy, typing, etc
    """
    import_mod = import_mod.strip()
    if import_mod == "pandas" or import_mod.startswith("pandas."):
        return import_mod
    return None


def module_to_file(repo_root: Path, mod: str) -> Optional[Path]:
    """
    Best-effort mapping from module name to file path inside repo.
    We try:
      pandas.foo.bar -> pandas/foo/bar.py
      pandas.foo -> pandas/foo/__init__.py
    """
    if not (mod == "pandas" or mod.startswith("pandas.")):
        return None
    rel = Path(*mod.split("."))
    cand1 = repo_root / (str(rel) + ".py")
    if cand1.exists():
        return cand1
    cand2 = repo_root / rel / "__init__.py"
    if cand2.exists():
        return cand2
    return None


def build_module_edges(
    repo_root: Path,
    exclude_tests: bool,
) -> pd.DataFrame:
    rows: List[Tuple[str, str]] = []
    for py in discover_python_files(repo_root):
        src_mod = path_to_module(repo_root, py)
        if not src_mod:
            continue
        if exclude_tests and is_test_module(src_mod):
            continue

        for imp in iter_imports_from_file(py):
            tgt = normalize_to_internal_pandas_module(imp)
            if not tgt:
                continue
            if exclude_tests and is_test_module(tgt):
                continue
            rows.append((src_mod, tgt))

    df = pd.DataFrame(rows, columns=["source", "target"]).drop_duplicates()
    return df


def build_file_edges_from_module_edges(
    repo_root: Path,
    mod_edges: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Tuple[str, str]] = []
    for s, t in mod_edges[["source", "target"]].itertuples(index=False):
        sp = module_to_file(repo_root, s)
        tp = module_to_file(repo_root, t)
        if sp is None or tp is None:
            continue
        rows.append((str(sp.relative_to(repo_root)), str(tp.relative_to(repo_root))))
    return pd.DataFrame(rows, columns=["source", "target"]).drop_duplicates()


def drop_hubs_by_targets(
    df: pd.DataFrame,
    drop_targets: Set[str],
) -> pd.DataFrame:
    if not drop_targets:
        return df
    return df[~df["target"].isin(drop_targets)].drop_duplicates()


def drop_hubs_by_indegree(
    df: pd.DataFrame,
    max_indegree: Optional[int],
) -> pd.DataFrame:
    if not max_indegree:
        return df
    indeg = df["target"].value_counts()
    hubs = set(indeg[indeg > max_indegree].index.tolist())
    if not hubs:
        return df
    return df[~df["target"].isin(hubs)].drop_duplicates()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Path to local pandas checkout (repo root)")
    ap.add_argument("--ref", default="pandas", help="Label string used in printouts (not a git ref)")
    ap.add_argument("--out", required=True, help="Output CSV path for module-level edges")
    ap.add_argument("--out-file", default="", help="Optional output CSV for file-level edges")
    ap.add_argument("--exclude-tests", action="store_true", help="Exclude pandas.tests and pandas._testing modules")
    ap.add_argument(
        "--drop-target",
        default="",
        help="Comma-separated list of exact target module names to drop (module-level only).",
    )
    ap.add_argument(
        "--max-indegree",
        type=int,
        default=0,
        help="Drop any target modules whose in-degree exceeds this threshold (module-level only). 0 disables.",
    )
    args = ap.parse_args()

    repo_root = Path(args.repo).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    drop_targets = {x.strip() for x in args.drop_target.split(",") if x.strip()}
    max_indegree = args.max_indegree if args.max_indegree > 0 else None

    mod_edges = build_module_edges(repo_root, exclude_tests=args.exclude_tests)
    mod_edges = drop_hubs_by_targets(mod_edges, drop_targets)
    mod_edges = drop_hubs_by_indegree(mod_edges, max_indegree)

    nodes = len(set(mod_edges.source) | set(mod_edges.target))
    print(f"Wrote {out_path} edges={len(mod_edges)} nodes={nodes}")
    mod_edges.to_csv(out_path, index=False)

    if args.out_file:
        out_file = Path(args.out_file).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        file_edges = build_file_edges_from_module_edges(repo_root, mod_edges)
        file_nodes = len(set(file_edges.source) | set(file_edges.target))
        print(f"Wrote {out_file} edges={len(file_edges)} nodes={file_nodes}")
        file_edges.to_csv(out_file, index=False)


if __name__ == "__main__":
    main()

