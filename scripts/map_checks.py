"""
map_checks.py

Two checks of the 100 m maps against their own native cells.

Table A6     the 100 m map averaged over each native cell, against the
             observed cell value
Section 4.5  share of the variance inside native cells (Equation 3), and the
             sums of squares inside cells of the model field and of the
             residual surface, relative to that of the final map

Usage: python scripts/map_checks.py [project_root]
Writes results/tables/coarse_reconstruction_abs.csv, texture_components.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from texture_diagnostics import CITIES, PERIODS, TARGETS, band

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
TAB = ROOT / "results" / "tables"


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    recon, parts = [], []
    for c in CITIES:
        for p in PERIODS:
            f = ROOT / "S5P_downscaling" / f"{c}_{p}_downscaled.tif"
            for t in TARGETS:
                fine, resid, coarse = band(f, t), band(f, f"{t}_resid"), band(f, f"{t}_coarse")
                m = np.isfinite(fine) & np.isfinite(coarse) & np.isfinite(resid)
                if m.sum() < 100:
                    continue
                d = pd.DataFrame(dict(fine=fine[m], resid=resid[m], cell=np.round(coarse[m], 8)))
                d["model"] = d.fine - d.resid
                g = d.groupby("cell")
                # observed cell value against the mean of its 100 m pixels
                obs, est = g.fine.mean().index.to_numpy(), g.fine.mean().to_numpy()
                e = np.abs(est - obs)
                rmse = np.sqrt(np.mean((est - obs) ** 2))
                recon.append(dict(city=c, period=p, target=t, cells=len(obs), median_abs=np.median(e),
                                  p90_abs=np.percentile(e, 90), median_rel_pct=100 * np.median(e / np.abs(obs)),
                                  rmse=rmse, mean_abs_obs=np.abs(obs).mean(),
                                  rmse_rel_pct=100 * rmse / np.abs(obs).mean()))
                # sums of squares inside cells
                inside = lambda k: ((d[k] - g[k].transform("mean")) ** 2).sum()
                parts.append(dict(city=c, period=p, target=t,
                                  share_within_cells=inside("fine") / ((d.fine - d.fine.mean()) ** 2).sum(),
                                  model_over_final=inside("model") / inside("fine"),
                                  residual_over_final=inside("resid") / inside("fine")))
    for name, rows in (("coarse_reconstruction_abs", recon), ("texture_components", parts)):
        out = pd.DataFrame(rows)
        out.to_csv(TAB / f"{name}.csv", index=False)
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
