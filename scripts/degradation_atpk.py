"""
degradation_atpk.py

Stronger baselines for the degradation test.
Same data, folds, cap and Random Forest as degradation_bootstrap.py. For each
city, target and factor, five downscalers are scored on the same pixels:

  bilinear   bilinear interpolation of the coarse cells (main baseline)
  atpk       area-to-point ordinary kriging of the coarse cells (no predictors)
  rf         Random Forest + bilinear residual correction (main method, Eq. 1)
  rf_mp      rf, then a constant per coarse cell so the fine pixels of each
             cell average exactly to the observed cell value (mean-preserving)
  rf_atpk    Random Forest + area-to-point kriging of the residuals (ATPRK)

Area-to-point kriging: exponential point covariance; each coarse cell is
discretised by the fine pixel centres it contains; the point range is
fitted so the regularised block variogram matches the empirical variogram
of the coarse values (pooled over months after scaling each month by its
variance; ordinary-kriging weights do not depend on the sill). Ordinary
kriging uses the 5 x 5 coarse cells around each pixel. Weights are cached
by sub-cell position and neighbour pattern.

Paired 30 km block bootstrap (1000 resamples): RMSE of each method relative
to bilinear (%) with 95% interval, and rf_atpk relative to atpk.

Usage: python scripts/degradation_atpk.py <project_root> <region> <target> [year]
  e.g. python scripts/degradation_atpk.py . Luxembourg NO2 2019
No year means 2025. Appends to results/tables/degradation_atpk[<year>].csv
"""
import sys
from pathlib import Path

import types

import numpy as np
import pandas as pd

try:
    import xgboost  # noqa: F401  (not needed here)
except ImportError:
    sys.modules["xgboost"] = types.SimpleNamespace(XGBRegressor=None)
try:
    import ee  # noqa: F401  (only the pipeline constants are used)
except ImportError:
    from unittest import mock
    sys.modules["ee"] = mock.MagicMock()
import extra_analysis as E
from kriging import ATPK, block_grid, emp_variogram, fit_range
import s5p_pipeline as P

ROOT = Path(sys.argv[1])
CITY, KEY = sys.argv[2], sys.argv[3]
YEAR = sys.argv[4] if len(sys.argv) > 4 else ""
TAB = ROOT / "results" / "tables"
OUT = TAB / f"degradation_atpk{YEAR}.csv"
N_BOOT = 1000


def run(d, names, factor, rng):
    cs = P.TARGETS[KEY]["coarse"]
    ds = cs * factor
    d = d.copy()
    d["cx"], d["cy"] = d.ix // factor, d.iy // factor
    d["sx"], d["sy"] = d.ix - d.cx * factor, d.iy - d.cy * factor
    agg = d.groupby(["month", "cx", "cy"])[names + ["target", "land_frac"]].mean().reset_index()
    tr = agg[(agg.land_frac >= P.LAND_MIN) & agg.target.notna()].dropna(subset=names)
    mu_d = agg.groupby("month").target.mean()
    tr = E.cap(tr)
    y = E.detrend(tr, mu_d, KEY)
    ev = d[(d.land_frac >= P.LAND_MIN)].dropna(subset=names)
    rf = E.make("rf").fit(tr[names], y)

    # monthly residuals and targets at the coarse scale
    months = {}
    pool_t, pool_r = {}, {}
    for month, dm in ev.groupby("month"):
        am = agg[agg.month == month].dropna(subset=["target"])
        pc = rf.predict(dm[names])
        if P.TARGETS[KEY].get("detrend"):
            pc = pc + mu_d.loc[month]
        pa = (pd.DataFrame({"cx": dm.cx.to_numpy(), "cy": dm.cy.to_numpy(), "p": pc})
              .groupby(["cx", "cy"]).p.mean())
        r_cell = (am.set_index(["cx", "cy"]).target - pa).dropna()
        if len(am) < 4 or len(r_cell) < 4:
            continue
        months[month] = (dm, am, pc, r_cell)
        for vals, cx, cy, pool in ((am.target.to_numpy(), am.cx.to_numpy(), am.cy.to_numpy(), pool_t),
                                   (r_cell.to_numpy(), np.array([i[0] for i in r_cell.index]),
                                    np.array([i[1] for i in r_cell.index]), pool_r)):
            if len(vals) < 5 or np.var(vals) == 0:
                continue
            s, c = emp_variogram((vals - vals.mean()) / vals.std(), cx, cy)
            for k in s:
                a = pool.setdefault(k, [0.0, 0])
                a[0] += s[k]
                a[1] += c[k]

    at_t, at_r = ATPK(factor), ATPK(factor)
    a_t = fit_range(at_t, pool_t)
    a_r = fit_range(at_r, pool_r)

    preds = {m: [] for m in ["bilinear", "atpk", "rf", "rf_mp", "rf_atpk"]}
    obs, blk = [], []
    for month, (dm, am, pc, r_cell) in months.items():
        keep = dm.target.notna().to_numpy()
        x, yy = dm.x.to_numpy(), dm.y.to_numpy()
        cx, cy = dm.cx.to_numpy(), dm.cy.to_numpy()
        sx, sy = dm.sx.to_numpy(), dm.sy.to_numpy()
        bil = E.to_fine(am.target.to_numpy(), am.cx.to_numpy(), am.cy.to_numpy(), x, yy, ds)
        g, x0, y0 = block_grid(am.target.to_numpy(), am.cx.to_numpy(), am.cy.to_numpy())
        inside = (cx - x0 >= 0) & (cy - y0 >= 0) & (cx - x0 < g.shape[0]) & (cy - y0 < g.shape[1])
        atp = np.full(len(dm), np.nan)
        atp[inside] = at_t.predict(g, x0, y0, cx[inside], cy[inside], sx[inside], sy[inside])
        ci = np.array(r_cell.index.tolist())
        rb = E.to_fine(r_cell.to_numpy(), ci[:, 0], ci[:, 1], x, yy, ds)
        rf_b = pc + rb
        # mean preserving: shift each coarse cell so its land pixels average to the cell value
        f = pd.DataFrame({"cx": cx, "cy": cy, "p": rf_b})
        mean_c = f.groupby(["cx", "cy"]).p.transform("mean").to_numpy()
        tgt = am.set_index(["cx", "cy"]).target
        tv = tgt.reindex(list(zip(cx, cy))).to_numpy()
        rf_mp = np.where(np.isfinite(tv), rf_b + tv - mean_c, rf_b)
        gr, rx0, ry0 = block_grid(r_cell.to_numpy(), ci[:, 0], ci[:, 1])
        ins = (cx - rx0 >= 0) & (cy - ry0 >= 0) & (cx - rx0 < gr.shape[0]) & (cy - ry0 < gr.shape[1])
        ra = np.full(len(dm), np.nan)
        ra[ins] = at_r.predict(gr, rx0, ry0, cx[ins], cy[ins], sx[ins], sy[ins])
        ra = np.where(np.isfinite(ra), ra, rb)
        atp = np.where(np.isfinite(atp), atp, bil)
        obs.append(dm.target.to_numpy()[keep])
        blk.append(dm.block.to_numpy()[keep])
        for m, v in (("bilinear", bil), ("atpk", atp), ("rf", rf_b), ("rf_mp", rf_mp), ("rf_atpk", pc + ra)):
            preds[m].append(v[keep])
    o = np.concatenate(obs)
    b = np.concatenate(blk)
    P_ = {m: np.concatenate(v) for m, v in preds.items()}
    ok = np.isfinite(o) & np.all([np.isfinite(p) for p in P_.values()], axis=0)
    o, b = o[ok], b[ok]
    P_ = {m: p[ok] for m, p in P_.items()}

    ub, inv = np.unique(b, return_inverse=True)
    counts = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=N_BOOT)
    n = np.bincount(inv, minlength=len(ub)).astype(float)
    nb = counts @ n
    sse = {m: np.bincount(inv, (p - o) ** 2, len(ub)) for m, p in P_.items()}
    rb_ = {m: np.sqrt(counts @ s / nb) for m, s in sse.items()}
    rm = {m: np.sqrt(np.mean((p - o) ** 2)) for m, p in P_.items()}
    rows = []
    for m, ref in [("atpk", "bilinear"), ("rf", "bilinear"), ("rf_mp", "bilinear"),
                   ("rf_atpk", "bilinear"), ("rf_atpk", "atpk"), ("rf", "atpk")]:
        rel = (rb_[m] / rb_[ref] - 1) * 100
        rows.append(dict(city=CITY, target=KEY, factor=factor, coarse_km=ds / 1000, model=m, ref=ref,
                         rmse=rm[m], rmse_ref=rm[ref], rel_pct=(rm[m] / rm[ref] - 1) * 100,
                         lo=np.percentile(rel, 2.5), hi=np.percentile(rel, 97.5),
                         n_blocks=len(ub), n_pix=len(o), range_target_blocks=a_t, range_resid_blocks=a_r))
    return rows


def main():
    rng = np.random.default_rng(42)
    d = E.load(CITY, KEY, YEAR)
    names = P.names_for(KEY)
    rows = []
    for f in E.FACTORS:
        rows += run(d, names, f, rng)
        print(CITY, KEY, f, "done", flush=True)
    new = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        old = pd.read_csv(OUT)
        old = old[~((old.city == CITY) & (old.target == KEY))]
        new = pd.concat([old, new])
    new.to_csv(OUT, index=False)
    print(pd.DataFrame(rows)[["factor", "model", "ref", "rel_pct", "lo", "hi"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
