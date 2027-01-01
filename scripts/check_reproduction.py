"""
check_reproduction.py

Compares the output of ground_tests.py and ground_checks.py in results/ with the values behind the
paper in results/reference/. Prints the largest difference in each file.

Usage: python scripts/check_reproduction.py
"""
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
KEYS = {"within_cells": ["region", "year", "map"], "within_cells_pooled": ["year", "map"],
        "held_out": ["region", "year", "model"], "transfer": ["region", "year", "model"],
        "ranking": ["region", "year"], "checks": ["region", "year"], "checks_site_type": ["year"]}
ok = True
for name, keys in KEYS.items():
    a = pd.read_csv(R / f"{name}.csv").set_index(keys).sort_index()
    b = pd.read_csv(R / "reference" / f"{name}.csv").set_index(keys).sort_index()
    diff = (a - b).abs().max().max()
    good = a.index.equals(b.index) and diff < 1e-6
    ok &= good
    print(f"{name:22s} {len(a):3d} rows   largest difference {diff:.1e}   {'same' if good else 'DIFFERENT'}")
sys.exit(0 if ok else 1)
