#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Dict, Set, List

import pandas as pd


def is_test_path(p: Path) -> bool:
    # conservative: only treat explicit tests directories / filenames as tests
    parts = {x.lower() for x in p.parts}
    if "tests" in parts or "test" in parts:
        return True
    name = p.name.lower()
    return name.startswith("test_") or name.endswith("_test.py")


def module_name_for_file(pkg: str, pkg_root: Path, file_path: Path) -> str:
    rel = file_path.relative_to(pkg_root).with_suffix("")  # drop .py
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return pkg
    return pkg + "." + ".".join(parts)


def resolve_from_import(
    current_mod: str,
    node: ast.ImportFrom,
) -> Optional[str]:
    """
    Resolve ast.ImportFrom into an absolute module string.

    Examples:
      current_mod = sklearn.linear_model._base
      from .utils import X -> sklearn.linear_model.utils
      from ..base import Y -> sklearn.base
      from . import foo -> sklearn.linear_model
    """
    if node.level is None:
        lvl = 0
    else:
        lvl = int(node.level)

    base = current_mod

    # base is a module; moving "up" means dropping components
    # e.g. lvl=1 means same package, lvl=2 means parent, etc.
    # We treat current_mod as a module; imports are relative to its package.
    base_parts = base.split(".")
    if lvl > 0:
        # relative to package: drop the last component (the module name) first
        # then go up (lvl-1) more packages
        if len(base_parts) >= 1:
            base_parts = base_parts[:-1]
        up = lvl - 1
        if up > 0:
            base_parts = base_parts[:-up] if up < len(base_parts) else []
        base = ".".join(base_parts)

    if node.module:
        if base:
            return base + "." + node.module
        return node.module
    else:
        # "from . import x" -> base module itself
        return base if base else None


def imported_module_candidates(
    current_mod: str,
    node: ast.AST,
) -> Iterable[str]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name:
                yield alias.name
    elif isinstance(node, ast.ImportFrom):
        mod = resolve_from_import(current_mod, node)
        if mod:
            yield mod


def to_file_id(pkg_root: Path, p: Path) -> str:
    # stable-ish file id for file-graph mode
    return str(p.relative_to(pkg_root.parent))


@dataclass
class ExtractResult:
    edges: pd.DataFrame
    files_edges: Optional[pd.DataFrame]
    debug: Dict[str, int]


def extract_edges(
    repo: Path,
    pkg: str,
    exclude_tests: bool,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, int]]:
    """
    Returns:
      module_edges: (source_module, target_module)
      file_edges: (source_file, target_module) [or source_file,target_file not possible without mapping]
      debug stats
    """
    pkg_root = repo / pkg
    if not pkg_root.exists():
        raise FileNotFoundError(f"Package root not found: {pkg_root} (repo={repo})")

    py_files = sorted(pkg_root.rglob("*.py"))
    debug = {
        "py_files_total": len(py_files),
        "py_files_used": 0,
        "py_files_skipped_tests": 0,
        "parse_errors": 0,
        "import_stmts_seen": 0,
        "edges_emitted": 0,
    }

    module_edges: List[Tuple[str, str]] = []
    file_edges: List[Tuple[str, str]] = []

    for fp in py_files:
        if exclude_tests and is_test_path(fp):
            debug["py_files_skipped_tests"] += 1
            continue

        src_mod = module_name_for_file(pkg, pkg_root, fp)
        src_file_id = to_file_id(pkg_root, fp)

        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            debug["parse_errors"] += 1
            continue

        debug["py_files_used"] += 1

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                debug["import_stmts_seen"] += 1
                for tgt in imported_module_candidates(src_mod, node):
                    # keep only imports within this package namespace
                    if tgt == pkg or tgt.startswith(pkg + "."):
                        module_edges.append((src_mod, tgt))
                        file_edges.append((src_file_id, tgt))
                        debug["edges_emitted"] += 1

    return module_edges, file_edges, debug


def apply_filters(
    df: pd.DataFrame,
    drop_targets: Set[str],
    max_indegree: Optional[int],
) -> pd.DataFrame:
    df = df.drop_duplicates()
    if drop_targets:
        df = df[~df["target"].isin(drop_targets)].copy()
    if max_indegree is not None:
        indeg = df["target"].value_counts()
        keep = set(indeg[indeg <= max_indegree].index)
        df = df[df["target"].isin(keep)].copy()
    return df.drop_duplicates()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to repo checkout/worktree")
    ap.add_argument("--package", required=True, help="top-level python package dir inside repo (e.g. pandas, sklearn)")
    ap.add_argument("--out", required=True, help="output CSV (module graph): columns source,target")
    ap.add_argument("--out-file", default=None, help="optional output CSV (file->module graph)")
    ap.add_argument("--exclude-tests", action="store_true")
    ap.add_argument("--drop-target", default="", help="comma-separated target modules to drop exactly")
    ap.add_argument("--max-indegree", type=int, default=None)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    pkg = args.package.strip()

    drop_targets = {x.strip() for x in args.drop_target.split(",") if x.strip()}

    mod_edges, file_edges, debug = extract_edges(
        repo=repo,
        pkg=pkg,
        exclude_tests=args.exclude_tests,
    )

    mod_df = pd.DataFrame(mod_edges, columns=["source", "target"])
    mod_df = apply_filters(mod_df, drop_targets, args.max_indegree)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    mod_df.to_csv(args.out, index=False)

    if args.out_file:
        file_df = pd.DataFrame(file_edges, columns=["source", "target"])
        file_df = apply_filters(file_df, drop_targets, args.max_indegree)
        Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
        file_df.to_csv(args.out_file, index=False)

    nodes = len(set(mod_df["source"]) | set(mod_df["target"]))
    print(f"Wrote {args.out} edges={len(mod_df)} nodes={nodes}")

    if args.out_file:
        nodes2 = len(set(file_df["source"]) | set(file_df["target"]))
        print(f"Wrote {args.out_file} edges={len(file_df)} nodes={nodes2}")

    if args.debug:
        print("[DEBUG]")
        for k in sorted(debug):
            print(f" {k}: {debug[k]}")


if __name__ == "__main__":
    main()

