"""
rf_tuning.py

Sensitivity of the Random Forest to its hyperparameters.
For NO2, CO and AOD in each city, four settings are scored with the blocked
cross-validation of Section 3.2 (skill) and the factor-3 degradation test
of Section 3.3 (RMSE relative to bilinear, %). Setting "base" is the one
used for the maps.

Usage: python scripts/rf_tuning.py <project_root> <city> <target>
Appends to results/tables/rf_tuning.csv
"""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import xgboost  # noqa: F401
except ImportError:
    sys.modules["xgboost"] = types.SimpleNamespace(XGBRegressor=None)
try:
    import ee  # noqa: F401
except ImportError:
    from unittest import mock
    sys.modules["ee"] = mock.MagicMock()
from sklearn.ensemble import RandomForestRegressor

import extra_analysis as E
import s5p_pipeline as P

ROOT = Path(sys.argv[1])
CITY, KEY = sys.argv[2], sys.argv[3]
OUT = ROOT / "results" / "tables" / "rf_tuning.csv"
SETTINGS = {
    "base": dict(min_samples_leaf=5, max_features="sqrt", max_samples=0.7),
    "leaf1": dict(min_samples_leaf=1, max_features="sqrt", max_samples=0.7),
    "leaf20": dict(min_samples_leaf=20, max_features="sqrt", max_samples=0.7),
    "mtry0.5": dict(min_samples_leaf=5, max_features=0.5, max_samples=0.7),
}


def rf(s):
    return RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42, **s)


def main():
    d = E.load(CITY, KEY)
    names = P.names_for(KEY)
    # blocked CV
    tr = d[(d.land_frac >= P.LAND_MIN) & d.target.notna()].dropna(subset=names)
    tr = E.cap(tr)
    y = E.detrend(tr, d.groupby("month").target.mean(), KEY)
    # degradation, factor 3
    f = 3
    cs = P.TARGETS[KEY]["coarse"]
    ds = cs * f
    g = d.copy()
    g["cx"], g["cy"] = g.ix // f, g.iy // f
    agg = g.groupby(["month", "cx", "cy"])[names + ["target", "land_frac"]].mean().reset_index()
    trc = agg[(agg.land_frac >= P.LAND_MIN) & agg.target.notna()].dropna(subset=names)
    mu_d = agg.groupby("month").target.mean()
    trc = E.cap(trc)
    yc = E.detrend(trc, mu_d, KEY)
    ev = g[(g.land_frac >= P.LAND_MIN)].dropna(subset=names)
    rows = []
    for name, s in SETTINGS.items():
        p = np.full(len(tr), np.nan)
        for k in range(P.K):
            te = (tr.fold == k).to_numpy()
            p[te] = rf(s).fit(tr.loc[~te, names], y[~te]).predict(tr.loc[te, names])
        skill = 1 - np.mean((p - y) ** 2) / np.var(y)
        fit = rf(s).fit(trc[names], yc)
        se_m, se_b = 0.0, 0.0
        for month, dm in ev.groupby("month"):
            am = agg[agg.month == month]
            keep = dm.target.notna().to_numpy()
            bil = E.to_fine(am.target.to_numpy(), am.cx.to_numpy(), am.cy.to_numpy(),
                            dm.x.to_numpy(), dm.y.to_numpy(), ds)
            pc = fit.predict(dm[names])
            if P.TARGETS[KEY].get("detrend"):
                pc = pc + mu_d.loc[month]
            pa = (pd.DataFrame({"cx": dm.cx.to_numpy(), "cy": dm.cy.to_numpy(), "p": pc})
                  .groupby(["cx", "cy"]).p.mean())
            r = (am.set_index(["cx", "cy"]).target - pa).dropna()
            ci = np.array(r.index.tolist())
            res = E.to_fine(r.to_numpy(), ci[:, 0], ci[:, 1], dm.x.to_numpy(), dm.y.to_numpy(), ds)
            o = dm.target.to_numpy()[keep]
            m_ = (pc + res)[keep]
            b_ = bil[keep]
            ok = np.isfinite(o) & np.isfinite(m_) & np.isfinite(b_)
            se_m += ((m_[ok] - o[ok]) ** 2).sum()
            se_b += ((b_[ok] - o[ok]) ** 2).sum()
        rows.append(dict(city=CITY, target=KEY, setting=name, cv_skill=skill,
                         degr_f3_rel_pct=(np.sqrt(se_m / se_b) - 1) * 100))
        print(name, round(skill, 3), round(rows[-1]["degr_f3_rel_pct"], 1), flush=True)
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        new = pd.concat([old[~((old.city == CITY) & (old.target == KEY))], new])
    new.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
