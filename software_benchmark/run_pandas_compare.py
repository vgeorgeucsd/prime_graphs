#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import os
from contextlib import contextmanager
import pandas as pd

from prime_graphs.run_compare import run_all_methods


def find_repo_root() -> Path:
    # This file is: <repo>/prime_graphs/software_benchmark/run_pandas_compare.py
    return Path(__file__).resolve().parents[2]


REPO_ROOT = find_repo_root()
RESULTS = REPO_ROOT / "software_results"


@contextmanager
def pushd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def run(import_csv: Path, prefix: str, directed: bool = True):
    df = pd.read_csv(import_csv)
    if not {"source", "target"} <= set(df.columns):
        raise ValueError(f"{import_csv} must have columns: source,target")

    edges = list(zip(df["source"], df["target"]))

    # run_all_methods writes outputs relative to CWD, so run inside RESULTS
    with pushd(RESULTS):
        run_all_methods(
            edges=edges,
            out_prefix=prefix,
            directed=directed,
            save_edges=True,
            # don’t force K to match infomap for these graphs
            match_k_to_infomap=False,
            k=20,
            k_cap=50,
            alpha=0.85,
            seed=7,
        )


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] repo_root={REPO_ROOT}")
    print(f"[INFO] results_dir={RESULTS}")

    datasets = [
        ("pandas15_imports_internal_notests_nohubs.csv", "pandas15_mod_notests_nohubs"),
        ("pandas20_imports_internal_notests_nohubs.csv", "pandas20_mod_notests_nohubs"),
        ("pandas15_files_notests_nohubs.csv", "pandas15_file_notests_nohubs"),
        ("pandas20_files_notests_nohubs.csv", "pandas20_file_notests_nohubs"),
    ]

    for fname, prefix in datasets:
        path = RESULTS / fname
        if not path.exists():
            print(f"[SKIP] missing {path}")
            continue
        print(f"[RUN] {prefix} <- {path.name}")
        run(path, prefix, directed=True)

    print(f"Wrote outputs under: {RESULTS}")


if __name__ == "__main__":
    main()

