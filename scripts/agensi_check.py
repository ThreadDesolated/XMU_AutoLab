#!/usr/bin/env python3
"""AutoLab environment self-check.

Single file on purpose: it imports nothing from the ``autolab`` package, so it
runs from a temporary copy as well (some skill runners execute scripts that way).

Usage:
    python scripts/agensi_check.py

Exit code 0 means the minimum runtime requirements are present; 1 otherwise.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _version(module: str) -> str:
    try:
        mod = __import__(module)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:  # noqa: BLE001 - a broken optional package must not abort the check
        return "unknown"


def main() -> int:
    ok = True
    print("AutoLab environment check")
    print("-" * 46)

    py = ".".join(str(p) for p in sys.version_info[:3])
    print(f"python        : {py}  ({sys.executable})")
    if sys.version_info < (3, 10):
        print("  [FAIL] Python 3.10+ is required.")
        ok = False

    print(f"cwd           : {os.getcwd()}")
    repo = Path(__file__).resolve().parent.parent
    marker = repo / "autolab" / "__main__.py"
    if marker.is_file():
        print(f"repo          : {repo}  (the `autolab` package is next to this script)")
    else:
        print(f"repo          : {repo}  (warning: autolab/__main__.py not found)")

    print()
    print("required")
    for mod in ("numpy", "pandas"):
        if _has(mod):
            print(f"  {mod:<12}: OK  {_version(mod)}")
        else:
            print(f"  {mod:<12}: MISSING  ->  python -m pip install -r requirements-core.txt")
            ok = False

    print()
    print("optional (upgrades, not required)")
    optional = {
        "sklearn": "tree models: random_forest / extra_trees / gradient_boosting / knn",
        "joblib": "model export (pickle fallback is used when missing)",
        "fastapi": "web panel (python -m autolab serve)",
        "uvicorn": "web panel",
    }
    for mod, why in optional.items():
        state = f"OK  {_version(mod)}" if _has(mod) else "absent"
        print(f"  {mod:<12}: {state:<16} {why}")

    print()
    print("-" * 46)
    if ok:
        print("Ready. Next:")
        print("  python -m autolab demo          # offline end-to-end smoke test (~20s)")
        print("  python -m autolab serve --port 8000   # optional web panel")
        return 0
    print("Not ready: install the missing required packages above, then re-run this check.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
