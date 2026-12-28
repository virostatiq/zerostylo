"""Regression checker comparing measured benchmark JSONs against `baselines_v0.2.0.json`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _compare_nested(
    prefix: str, base: dict[str, Any], got: dict[str, Any], tol: float, failures: list[str]
) -> None:
    for k, bval in base.items():
        if k in ("n_pairs", "n_docs", "elapsed_sec", "feature_extraction_sec", "zerostylo_version", "dataset"):
            continue
        if isinstance(bval, dict):
            if k not in got or not isinstance(got[k], dict):
                failures.append(f"MISSING {prefix}{k}")
            else:
                _compare_nested(f"{prefix}{k}.", bval, got[k], tol, failures)
        elif isinstance(bval, (int, float)):
            gval = got.get(k)
            if gval is None:
                failures.append(f"MISSING {prefix}{k} (baseline={bval:.4f})")
            elif float(gval) < float(bval) - tol:
                failures.append(
                    f"DROP    {prefix}{k}: baseline={bval:.4f} got={float(gval):.4f} (diff={float(gval)-float(bval):+.4f})"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--sl-json", type=Path, default=None)
    parser.add_argument("--en-json", type=Path, default=None)
    parser.add_argument("--tol", type=float, default=0.005)
    args = parser.parse_args()

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    failures: list[str] = []

    if args.sl_json is not None and "sl" in base:
        got_sl = json.loads(args.sl_json.read_text(encoding="utf-8"))
        _compare_nested("sl.", base["sl"], got_sl, args.tol, failures)
    if args.en_json is not None and "en" in base:
        got_en = json.loads(args.en_json.read_text(encoding="utf-8"))
        _compare_nested("en.", base["en"], got_en, args.tol, failures)

    if failures:
        print(f"FAIL ({len(failures)} regressions, tol={args.tol}):")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print(f"PASS: all checked benchmark metrics within tol={args.tol}")


if __name__ == "__main__":
    main()
