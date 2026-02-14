#!/usr/bin/env python3
"""
Fetch dependency graphs from deps.dev for a list of packages + versions.

Key points:
- Query deps.dev GetPackage to obtain the authoritative version list.
- Select recent versions by publishedAt (fallback: semantic version).
- By default, exclude prerelease/dev releases (avoid RCs that deps.dev often lacks deps for).
- Save both raw dependency JSON and a simple edge list JSONL.

API docs: https://docs.deps.dev/api/v3/
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests
from packaging.version import InvalidVersion, Version

DEPSDEV_BASE = "https://api.deps.dev/v3"

_TAGGY_VERSION_RE = re.compile(
    r"(win|linux|mac|osx|manylinux|musllinux|amd64|x86|arm|aarch|ppc|s390|py2|py3|py\d)",
    re.IGNORECASE,
)

# -------------------------
# Helpers
# -------------------------


def _norm_system(system: str) -> str:
    return system.strip().upper()


def _ensure_outdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _safe_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _vkey(system: str, name: str, version: str) -> str:
    return f"{system}:{name}@{version}"


def _parse_dt(s: Optional[str]) -> Optional[datetime]:
    """Parse deps.dev timestamps like '2024-01-05T12:34:56Z' or '...+00:00'."""
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _is_clean_release_version(v: str) -> bool:
    """
    Keep canonical PEP440-ish versions like:
      - 2.2.3, 1.5.0, 1.0.0.post1
    Drop weird artifact-tagged strings like:
      - 0.10.0.win-amd64-py2.7
      - 2.23.0-py2.7
    """
    if "-" in v:
        return False
    if _TAGGY_VERSION_RE.search(v):
        return False
    try:
        Version(v)
    except InvalidVersion:
        return False
    return True


def select_recent_versions(
    pkg_payload: Dict[str, Any],
    k: int,
    *,
    allow_prerelease: bool = False,
    allow_taggy: bool = False,
) -> List[str]:
    """
    Choose recent versions from deps.dev GetPackage response.

    Strategy:
    1) Filter out taggy artifact versions by default.
    2) Filter out prerelease/dev by default.
    3) Sort by publishedAt desc when available.
    4) Fallback to semantic version desc.
    """
    versions = pkg_payload.get("versions", []) or []
    items: List[Tuple[Optional[datetime], Version, str]] = []

    for vobj in versions:
        vstr = (vobj.get("versionKey") or {}).get("version")
        if not vstr:
            continue

        if (not allow_taggy) and (not _is_clean_release_version(vstr)):
            continue

        try:
            vv = Version(vstr)
        except InvalidVersion:
            continue

        if (not allow_prerelease) and (vv.is_prerelease or vv.is_devrelease):
            continue

        dt = _parse_dt(vobj.get("publishedAt"))
        items.append((dt, vv, vstr))

    if not items:
        # Relax prerelease filter if nothing left
        for vobj in versions:
            vstr = (vobj.get("versionKey") or {}).get("version")
            if not vstr:
                continue
            if (not allow_taggy) and (not _is_clean_release_version(vstr)):
                continue
            try:
                vv = Version(vstr)
            except InvalidVersion:
                continue
            dt = _parse_dt(vobj.get("publishedAt"))
            items.append((dt, vv, vstr))

    # Sort: dated versions first, newest to oldest; then semantic version
    items.sort(key=lambda t: (t[0] is None, t[0] or datetime.min, t[1]), reverse=True)

    # Deduplicate while preserving order
    out: List[str] = []
    seen = set()
    for _, _, vstr in items:
        if vstr in seen:
            continue
        seen.add(vstr)
        out.append(vstr)
        if len(out) >= k:
            break

    return out


def _get_json(url: str, timeout: int = 60) -> Dict[str, Any]:
    r = requests.get(url, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"deps.dev {r.status_code} for {url}: {r.text[:500]}")
    return r.json()


# -------------------------
# deps.dev API calls
# -------------------------


def depsdev_get_package(system: str, pkg: str) -> Dict[str, Any]:
    system_u = _norm_system(system)
    url = f"{DEPSDEV_BASE}/systems/{system_u}/packages/{requests.utils.quote(pkg, safe='')}"
    return _get_json(url)


def depsdev_get_dependencies(system: str, pkg: str, version: str) -> Dict[str, Any]:
    system_u = _norm_system(system)
    url = (
        f"{DEPSDEV_BASE}/systems/{system_u}/packages/{requests.utils.quote(pkg, safe='')}"
        f"/versions/{requests.utils.quote(version, safe='')}:dependencies"
    )
    return _get_json(url)


# -------------------------
# Output conversion
# -------------------------


def depsdev_dependencies_to_edgelist(dep_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes = dep_json.get("nodes", []) or []
    edges = dep_json.get("edges", []) or []

    idx_to_node: Dict[int, str] = {}
    for i, n in enumerate(nodes):
        vk = (n.get("versionKey") or {})
        sys_ = vk.get("system") or ""
        name = vk.get("name") or ""
        ver = vk.get("version") or ""
        idx_to_node[i] = _vkey(sys_, name, ver) if (sys_ and name and ver) else str(i)

    out: List[Dict[str, Any]] = []
    for e in edges:
        fr = e.get("fromNode")
        to = e.get("toNode")
        if fr is None or to is None:
            continue
        out.append(
            {
                "from": idx_to_node.get(fr, str(fr)),
                "to": idx_to_node.get(to, str(to)),
                "requirement": e.get("requirement", ""),
                "dependencyType": e.get("dependencyType", ""),
            }
        )
    return out


# -------------------------
# CLI
# -------------------------


@dataclass
class PackageSpec:
    name: str


def parse_package_specs(pkgs: str) -> List[PackageSpec]:
    names = [p.strip() for p in pkgs.split(",") if p.strip()]
    if not names:
        raise ValueError("No packages provided.")
    return [PackageSpec(name=n) for n in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="e.g., PYPI, NPM")
    ap.add_argument("--packages", required=True, help="comma-separated package names")
    ap.add_argument("--versions", default="recent:3", help='either "recent:N" or comma-separated explicit versions')
    ap.add_argument("--outdir", default="data", help="output directory")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--allow-prerelease", action="store_true", help="include prerelease/dev versions (rc, beta, dev)")
    ap.add_argument("--allow-taggy", action="store_true", help="include artifact-tagged versions (win, py2, etc)")
    args = ap.parse_args()

    system_u = _norm_system(args.system)
    _ensure_outdir(args.outdir)

    specs = parse_package_specs(args.packages)

    # parse versions arg
    recent_n: Optional[int] = None
    explicit_versions: Optional[List[str]] = None
    if args.versions.startswith("recent:"):
        recent_n = int(args.versions.split(":", 1)[1])
    else:
        explicit_versions = [v.strip() for v in args.versions.split(",") if v.strip()]

    for spec in specs:
        pkg = spec.name

        # 1) Get authoritative versions
        pkg_info = depsdev_get_package(system_u, pkg)
        canon = (pkg_info.get("packageKey") or {}).get("name", pkg)

        if explicit_versions is not None:
            candidates = explicit_versions
        else:
            assert recent_n is not None
            candidates = select_recent_versions(
                pkg_info,
                k=recent_n * 5,  # overfetch candidates in case some have no deps graph
                allow_prerelease=args.allow_prerelease,
                allow_taggy=args.allow_taggy,
            )

        if not candidates:
            print(f"[WARN] No versions found on deps.dev for {system_u}:{canon}", file=sys.stderr)
            continue

        want = recent_n if recent_n is not None else len(candidates)
        got = 0

        for ver in candidates:
            if got >= want:
                break

            key = f"{system_u}:{canon}@{ver}"
            print(f"Fetching deps.dev dependencies for {key} ...")

            try:
                dep = depsdev_get_dependencies(system_u, canon, ver)
            except RuntimeError as e:
                msg = str(e).lower()
                if "404" in msg and "dependencies not found" in msg:
                    print(f"[SKIP] {key} -> dependencies not found (deps.dev)", file=sys.stderr)
                    continue
                print(f"[ERROR] {key} -> {e}", file=sys.stderr)
                continue

            # Save raw JSON
            stem = _safe_filename(f"{system_u}_{canon}_{ver}")
            raw_path = os.path.join(args.outdir, f"{stem}.json")
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(dep, f, indent=2)

            # Save edge list JSONL
            edges = depsdev_dependencies_to_edgelist(dep)
            edge_path = os.path.join(args.outdir, f"{stem}_edges.jsonl")
            with open(edge_path, "w", encoding="utf-8") as f:
                for row in edges:
                    f.write(json.dumps(row) + "\n")

            got += 1

        if recent_n is not None and got < recent_n:
            print(
                f"[WARN] Only fetched {got}/{recent_n} dependency graphs for {system_u}:{canon}. "
                f"(Some versions may lack deps.dev dependency data.)",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()

