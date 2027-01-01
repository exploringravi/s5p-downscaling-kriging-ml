"""
texture_diagnostics.py

Where does the 100 m pattern come from? Within one native cell, only the
static predictors (100 m to 1 km) and 1 km LST vary; ERA5-Land meteorology
(about 11 km) is almost constant. So the sub-cell texture of the Random
Forest field should repeat between seasons if it is a static imprint.

Texture = raw RF field (downscaled minus the interpolated residual band)
minus its mean over the native cell. Reported:
  r of texture, summer vs winter, per city and target
  r of texture between gas targets, per city and season
  with "years": r of texture, same season, 2025 vs each other year found
  (maps from export_tables.py years)
Usage: python scripts/texture_diagnostics.py [project_root] [years]
Writes results/tables/texture_season_r.csv, texture_pair_r.csv,
       texture_year_r.csv (years only)
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
DS = ROOT / "S5P_downscaling"
TAB = ROOT / "results" / "tables"
CITIES = ["Limassol", "Perugia", "Aachen"]
PERIODS = ["summer2025", "winter2025"]
TARGETS = ["NO2", "CO", "SO2", "O3", "AOD"]


def band(f, n):
    with rasterio.open(f) as s:
        a = s.read(list(s.descriptions).index(n) + 1).astype("float64")
    a[a == -9999] = np.nan
    return a


def texture(f, t):
    fine, resid, coarse = band(f, t), band(f, f"{t}_resid"), band(f, f"{t}_coarse")
    rf = fine - resid
    m = np.isfinite(rf) & np.isfinite(coarse)
    if m.sum() < 100:
        return None
    cell = pd.Series(np.round(coarse[m], 8))
    v = pd.Series(rf[m])
    out = np.full(rf.shape, np.nan)
    out[m] = (v - v.groupby(cell.values).transform("mean")).to_numpy()
    return out


def r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 100 else np.nan


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    tex = {}
    for c in CITIES:
        for p in PERIODS:
            for t in TARGETS:
                x = texture(DS / f"{c}_{p}_downscaled.tif", t)
                if x is not None:
                    tex[(c, p, t)] = x
    season = [dict(city=c, target=t, r_summer_winter=r(tex[(c, "summer2025", t)], tex[(c, "winter2025", t)]))
              for c in CITIES for t in TARGETS
              if (c, "summer2025", t) in tex and (c, "winter2025", t) in tex]
    pair = [dict(city=c, period=p, pair=f"{a}-{b}", r=r(tex[(c, p, a)], tex[(c, p, b)]))
            for c in CITIES for p in PERIODS for a, b in itertools.combinations(["NO2", "CO", "SO2", "O3"], 2)
            if (c, p, a) in tex and (c, p, b) in tex]
    s, q = pd.DataFrame(season), pd.DataFrame(pair)
    s.to_csv(TAB / "texture_season_r.csv", index=False)
    q.to_csv(TAB / "texture_pair_r.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(q.pivot_table(index=["city", "period"], columns="pair", values="r").round(2).to_string())


def years():
    import re
    rows = []
    for c in CITIES:
        for f in sorted(DS.glob(f"{c}_*_downscaled.tif")):
            m = re.match(rf"{c}_(summer|winter)(\d{{4}})_downscaled.tif", f.name)
            if not m or m.group(2) == "2025":
                continue
            ref = DS / f"{c}_{m.group(1)}2025_downscaled.tif"
            for t in TARGETS:
                a, b = texture(ref, t), texture(f, t)
                if a is not None and b is not None and a.shape == b.shape:
                    rows.append(dict(city=c, season=m.group(1), year=int(m.group(2)), target=t,
                                     r_vs_2025=r(a, b)))
    y = pd.DataFrame(rows)
    if y.empty:
        print("No maps for other years found.")
        return
    y.to_csv(TAB / "texture_year_r.csv", index=False)
    print(y.pivot_table(index=["city", "target"], columns=["season", "year"], values="r_vs_2025").round(2).to_string())


if __name__ == "__main__":
    main()
    if "years" in sys.argv[2:]:
        years()
