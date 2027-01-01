"""
ground_common.py

Shared functions for the tests against ground measurements of NO2
(Sections 3.6, 3.7 and 4.7 to 4.9 of the paper).

Inputs, in data/ground_test/ (written by prepare_ground_data.py):
  sites.csv                    one row per region, year and site
  grid_<region>_<year>.csv.gz  monthly 7 km NO2 columns of the region
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import stats

from kriging import ATPK, block_grid, emp_variogram, fit_range, to_fine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ground_test"
OUT = ROOT / "results"

REGIONS = ["Aachen", "Luxembourg", "Flanders"]   # regions of the test inside cells
YEARS = [2025, 2022, 2019]
CELL = 7000          # native NO2 cell, m
BLOCK = 30000        # spatial block, m
N_SUB = 10           # kriging sub-cells per side (700 m)
N_BOOT = 2000        # bootstrap resamples
N_PERM = 5000        # permutations inside cells
N_FOLDS, N_REPEATS = 5, 20

TO_LAEA = Transformer.from_crs(4326, 3035, always_xy=True)


# ------------------------------------------------------------------ inputs
def _label(x, y, size):
    return (x // size).astype(int).astype(str) + "_" + (y // size).astype(int).astype(str)


def load_sites(region, year):
    """Sites of one region and year, with cell and block labels."""
    d = pd.read_csv(DATA / "sites.csv", dtype={"station_id": str})
    d = d[(d.region == region) & (d.year == year)].reset_index(drop=True)
    d["x"], d["y"] = TO_LAEA.transform(d.lon.to_numpy(), d.lat.to_numpy())
    d["cell"] = _label(d.x, d.y, CELL)
    d["block"] = _label(d.x, d.y, BLOCK)
    return d


def add_kriging(d, region, year):
    """Adds the annual NO2 column at each site by area-to-point kriging
    (krig) and by bilinear interpolation (bilinear) of the 7 km field."""
    g = pd.read_csv(DATA / f"grid_{region}_{year}.csv.gz")
    # range of the point covariance, from variograms pooled over the 12 months
    pooled = {}
    for _, gm in g.groupby("month"):
        gm = gm.dropna()
        v = gm.target.to_numpy()
        s, c = emp_variogram((v - v.mean()) / v.std(),
                             (gm.x // CELL).astype(int).to_numpy(), (gm.y // CELL).astype(int).to_numpy())
        for k in s:
            a = pooled.setdefault(k, [0.0, 0])
            a[0] += s[k]
            a[1] += c[k]
    krig = ATPK(N_SUB)
    krig.rg = fit_range(krig, pooled)

    field = g.groupby(["x", "y"]).target.mean().dropna().reset_index()
    cx = (field.x // CELL).astype(int).to_numpy()
    cy = (field.y // CELL).astype(int).to_numpy()
    grid, x0, y0 = block_grid(field.target.to_numpy(), cx, cy)
    fx, fy = d.x.to_numpy() / CELL, d.y.to_numpy() / CELL
    ix, iy = fx.astype(int), fy.astype(int)
    d = d.copy()
    d["krig"] = krig.predict(grid, x0, y0, ix, iy,
                             ((fx - ix) * N_SUB).astype(int), ((fy - iy) * N_SUB).astype(int))
    d["bilinear"] = to_fine(field.target.to_numpy(), cx, cy, d.x.to_numpy(), d.y.to_numpy(), CELL)
    return d, krig.rg * CELL / 1000


def frame(region, year):
    """Complete cases for every map compared."""
    d, _ = add_kriging(load_sites(region, year), region, year)
    need = ["krig", "bilinear", "rf_no2", "rf_co", "obs", "built_1km"]
    return d.dropna(subset=need).reset_index(drop=True)


# ------------------------------------------------------------------ test inside cells
def within_cells(d, col, seed=1):
    """Pearson r between measured and mapped deviations from the cell mean,
    at sites that share a 7 km cell. Interval: bootstrap of cells.
    p value: two-sided permutation of the measurements inside cells."""
    rng = np.random.default_rng(seed)
    d = d.dropna(subset=[col, "obs"])
    d = d[d.groupby("cell").obs.transform("size") > 1]
    if d.cell.nunique() < 3:
        return None
    g = d.groupby("cell")
    obs_mean, map_mean = g.obs.transform("mean").to_numpy(), g[col].transform("mean").to_numpy()
    o, m = d.obs.to_numpy() - obs_mean, d[col].to_numpy() - map_mean
    members = [np.flatnonzero(d.cell.to_numpy() == c) for c in g.groups]

    def corr(a, b):
        ok = b @ b > 0 and a @ a > 0
        return (a @ b) / np.sqrt((a @ a) * (b @ b)) if ok else np.nan

    r = corr(o, m)
    perm = np.empty(N_PERM)
    for k in range(N_PERM):
        q = np.empty_like(o)
        for i in members:
            q[i] = o[rng.permutation(i)]
        perm[k] = corr(q, m)
    boot = []
    for _ in range(N_BOOT):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        boot.append(corr(o[i], m[i]))

    agree = pairs = 0
    for i in members:
        for a in range(len(i)):
            for b in range(a):
                s = (o[i[a]] - o[i[b]]) * (m[i[a]] - m[i[b]])
                agree += s > 0
                pairs += s != 0
    return dict(cells=len(members), sites=len(d), pairs=pairs, concordant_pct=100 * agree / max(pairs, 1),
                r=r, lo=np.nanpercentile(boot, 2.5), hi=np.nanpercentile(boot, 97.5),
                p=(np.sum(np.abs(perm) >= abs(r)) + 1) / (N_PERM + 1),
                sd_obs_pct=100 * np.sqrt(np.mean((o / obs_mean) ** 2)),
                sd_map_pct=100 * np.sqrt(np.mean((m / map_mean) ** 2)))


# ------------------------------------------------------------------ combined product
def design(d):
    """Predictors of each calibrated model. Equation 4 is `combined`:
    surface NO2 = a + b * kriged column + c * built-up fraction within 1 km."""
    return {"kriging": d[["krig"]].to_numpy(),
            "rf_map": d[["rf_no2"]].to_numpy(),
            "native": d[["native_no2"]].to_numpy(),
            "built_only": d[["built_1km"]].to_numpy(),
            "combined": d[["krig", "built_1km"]].to_numpy()}


def fit(X, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]


def predict(coef, X):
    return np.column_stack([np.ones(len(X)), X]) @ np.asarray(coef)


def held_out(d, models, seed=0):
    """Held-out predictions: 5 folds of 30 km blocks, averaged over 20 splits."""
    rng = np.random.default_rng(seed)
    y, blocks = d.obs.to_numpy(), d.block.unique()
    out = {k: np.zeros(len(d)) for k in models}
    for _ in range(N_REPEATS):
        fold_of = dict(zip(blocks, rng.permutation(np.arange(len(blocks)) % N_FOLDS)))
        fold = d.block.map(fold_of).to_numpy()
        for k, X in models.items():
            for j in range(N_FOLDS):
                tr = fold != j
                out[k][~tr] += predict(fit(X[tr], y[tr]), X[~tr]) / N_REPEATS
    return out


def block_members(d):
    return [np.flatnonzero(d.block.to_numpy() == b) for b in d.block.unique()]


def relative_rmse(y, preds, ref, block, seed=1):
    """RMSE of each model relative to `ref` (%), with a 95% block-bootstrap interval."""
    members = [np.flatnonzero(block == b) for b in np.unique(block)]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
             for _ in range(N_BOOT)]
    rmse = lambda v, i: np.sqrt(np.mean((v[i] - y[i]) ** 2))
    every = np.arange(len(y))
    out = {}
    for k, v in preds.items():
        b = [100 * (rmse(v, i) / rmse(preds[ref], i) - 1) for i in draws]
        out[k] = (100 * (rmse(v, every) / rmse(preds[ref], every) - 1), *np.percentile(b, [2.5, 97.5]))
    return out


# ------------------------------------------------------------------ ranking over a region
def ranking(d, seed=42):
    """Spearman rho of the 100 m map, kriging and the native cell value, and
    the gains of the 100 m map with 95% block-bootstrap intervals."""
    o, members = d.obs.to_numpy(), block_members(d)
    rng = np.random.default_rng(seed)
    rho = lambda c, i: stats.spearmanr(d[c].to_numpy()[i], o[i])[0]
    boot = []
    for _ in range(N_BOOT):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        r = rho("rf_no2", i)
        boot.append([r - rho("krig", i), r - rho("native_no2", i)])
    (klo, nlo), (khi, nhi) = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    every = np.arange(len(d))
    r, k, n = rho("rf_no2", every), rho("krig", every), rho("native_no2", every)
    return dict(n=len(d), passive=int((d["agg"] == "var").sum()), blocks=len(members),
                rho_100m=r, rho_kriging=k, rho_native=n,
                gain_kriging=r - k, gain_kriging_lo=klo, gain_kriging_hi=khi,
                gain_native=r - n, gain_native_lo=nlo, gain_native_hi=nhi)
