"""
extra_analysis.py

Local analysis of the <City>_<target>_grid.csv tables from export_tables.py.
No Earth Engine calls.

1. Blocked cross-validation (30 km blocks, 5 folds, same fold image as the
   pipeline) for five models:
     rf          Random Forest, 200 trees, min leaf 5, bag 0.7, sqrt features
                 (the settings of ee.Classifier.smileRandomForest)
     gbt         XGBoost, 400 trees, depth 6, learning rate 0.05, subsample 0.7
     lin         ordinary least squares on the same predictors
     rf_static   Random Forest on static predictors only (no meteo, no LST)
     rf_dynamic  Random Forest on meteo and LST only
   Scores pooled over months and per month. 95% confidence intervals from a
   block bootstrap (1000 resamples of 30 km blocks), and paired intervals for
   the skill difference of each model against rf.
2. Degradation test at three scales (factor 2, 3, 4: 14, 21, 28 km for the
   gases, 2, 3, 4 km for AOD) for rf, gbt and lin, each with the same
   residual correction as the pipeline, against bilinear interpolation.
3. Check against Earth Engine: local rf at factor 3 next to the EE
   rf_residual and bilinear scores in <City>_metrics.csv. Differences come
   from different RF implementations and from local bilinear edge handling.

Training follows the pipeline: land fraction >= 0.5, at most 3000 random
pixels per month, O3 trained on the monthly domain-mean anomaly.

Usage: python scripts/extra_analysis.py [project_root]
Needs: pip install scikit-learn xgboost
Writes results/tables/model_cv.csv, model_cv_monthly.csv,
       model_degradation.csv, check_vs_ee.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

import s5p_pipeline as P
from kriging import to_fine

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
DS = ROOT / "S5P_downscaling"
TAB = ROOT / "results" / "tables"
CITIES = ["Limassol", "Perugia", "Aachen"]
FACTORS = [2, 3, 4]
N_BOOT = 1000
CAP = P.MAX_SAMPLES_PER_MONTH
DYNAMIC = set(P.GROUPS["meteo"] + P.GROUPS["thermal"])


def make(model):
    if model.startswith("rf"):
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_samples=0.7,
                                     max_features="sqrt", n_jobs=-1, random_state=42)
    if model == "gbt":
        return XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.7,
                            colsample_bytree=0.8, n_jobs=-1, random_state=42)
    return LinearRegression()


def cols_for(model, names):
    if model == "rf_static":
        return [n for n in names if n not in DYNAMIC]
    if model == "rf_dynamic":
        return [n for n in names if n in DYNAMIC]
    return names


def cap(df):
    """At most CAP random rows per month, seeded by month as in the pipeline."""
    return pd.concat([g.sample(min(len(g), CAP), random_state=int(m))
                      for m, g in df.groupby("month")])


def scores(o, p):
    e = p - o
    mse = np.mean(e ** 2)
    return dict(n=len(o), bias=e.mean(), mae=np.abs(e).mean(), rmse=np.sqrt(mse),
                r=np.corrcoef(o, p)[0, 1], skill=1 - mse / np.var(o))


def load(city, key, year=""):
    """year: "" for 2025, or "2019" / "2022" for the other exports."""
    f = DS / f"{city}_{key}_grid{year}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f).drop(columns=["system:index", ".geo"], errors="ignore").replace(-9999, np.nan)
    cs = P.TARGETS[key]["coarse"]
    d["ix"] = np.floor(d.x / cs).astype(int)
    d["iy"] = np.floor(d.y / cs).astype(int)
    d["block"] = (np.floor(d.x / P.BLOCK).astype(int).astype(str) + "_"
                  + np.floor(d.y / P.BLOCK).astype(int).astype(str))
    return d


def detrend(rows, mu, key):
    """Monthly domain-mean anomaly for O3, as in sample_months(). mu is the
    mean of the target over the whole domain per month, not over the
    training rows."""
    if not P.TARGETS[key].get("detrend"):
        return rows.target.to_numpy()
    return (rows.target - rows.month.map(mu)).to_numpy()


# ------------------------------------------------------------------ 1. blocked CV
def boot(o, preds, blocks, rng):
    """Block bootstrap of skill and r for each model, plus paired skill
    difference against rf. Uses per-block sums so 1000 resamples are fast."""
    ub, inv = np.unique(blocks, return_inverse=True)
    counts = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=N_BOOT)
    out = {}
    for m, p in preds.items():
        s = np.stack([np.bincount(inv, w, len(ub)) for w in
                      (np.ones_like(o), o, o ** 2, p, p ** 2, o * p, (p - o) ** 2)], 1)
        n, so, soo, sp, spp, sop, see = (counts @ s).T
        var_o = soo / n - (so / n) ** 2
        var_p = spp / n - (sp / n) ** 2
        cov = sop / n - so * sp / n ** 2
        out[m] = dict(skill=1 - (see / n) / var_o, r=cov / np.sqrt(var_o * var_p))
    return out


def cv(d, key, names, rng):
    tr = d[(d.land_frac >= P.LAND_MIN) & d.target.notna()].dropna(subset=names)
    tr = cap(tr)
    y = detrend(tr, d.groupby("month").target.mean(), key)
    preds = {}
    for model in ["rf", "gbt", "lin", "rf_static", "rf_dynamic"]:
        cols = cols_for(model, names)
        p = np.full(len(tr), np.nan)
        for k in range(P.K):
            te = (tr.fold == k).to_numpy()
            p[te] = make(model).fit(tr.loc[~te, cols], y[~te]).predict(tr.loc[te, cols])
        preds[model] = p
    b = boot(y, preds, tr.block.to_numpy(), rng)
    rows, monthly = [], []
    for model, p in preds.items():
        row = dict(model=model, **scores(y, p))
        for s in ("skill", "r"):
            row[f"{s}_lo"], row[f"{s}_hi"] = np.nanpercentile(b[model][s], [2.5, 97.5])
        dsk = b[model]["skill"] - b["rf"]["skill"]
        row["d_skill_vs_rf"] = row["skill"] - scores(y, preds["rf"])["skill"]
        row["d_skill_lo"], row["d_skill_hi"] = np.nanpercentile(dsk, [2.5, 97.5])
        rows.append(row)
        for m in sorted(tr.month.unique()):
            sel = (tr.month == m).to_numpy()
            monthly.append(dict(model=model, month=m, **scores(y[sel], p[sel])))
    return rows, monthly


# ------------------------------------------------------------------ 2. degradation
def degradation(d, key, names, factor):
    cs = P.TARGETS[key]["coarse"]
    ds = cs * factor
    d = d.copy()
    d["cx"], d["cy"] = d.ix // factor, d.iy // factor
    agg = d.groupby(["month", "cx", "cy"])[names + ["target", "land_frac"]].mean().reset_index()
    tr = agg[(agg.land_frac >= P.LAND_MIN) & agg.target.notna()].dropna(subset=names)
    mu_d = agg.groupby("month").target.mean()   # domain mean at the coarse scale
    tr = cap(tr)
    y = detrend(tr, mu_d, key)
    ev = d[(d.land_frac >= P.LAND_MIN)].dropna(subset=names)
    out = {}
    fits = {m: make(m).fit(tr[names], y) for m in ["rf", "gbt", "lin"]}
    res = {m: [] for m in list(fits) + ["bilinear"]}
    obs = []
    for month, dm in ev.groupby("month"):
        am = agg[agg.month == month]
        bil = to_fine(am.target.to_numpy(), am.cx.to_numpy(), am.cy.to_numpy(),
                      dm.x.to_numpy(), dm.y.to_numpy(), ds)
        keep = dm.target.notna().to_numpy()
        obs.append(dm.target.to_numpy()[keep])
        res["bilinear"].append(bil[keep])
        for m, fit in fits.items():
            pc = fit.predict(dm[names])
            if P.TARGETS[key].get("detrend"):
                pc = pc + mu_d.loc[month]
            pa = (pd.DataFrame({"cx": dm.cx.to_numpy(), "cy": dm.cy.to_numpy(), "p": pc})
                  .groupby(["cx", "cy"]).p.mean())
            cell = am.set_index(["cx", "cy"]).target
            r_cell = (cell - pa).dropna()
            if r_cell.empty:
                res[m].append(np.full(keep.sum(), np.nan))
                continue
            ci = np.array(r_cell.index.tolist())
            resid = to_fine(r_cell.to_numpy(), ci[:, 0], ci[:, 1], dm.x.to_numpy(), dm.y.to_numpy(), ds)
            res[m].append((pc + resid)[keep])
    o = np.concatenate(obs)
    for m, parts in res.items():
        p = np.concatenate(parts)
        ok = np.isfinite(p)
        out[m] = scores(o[ok], p[ok])
    return out, ds


# ------------------------------------------------------------------ main
def main():
    TAB.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    cv_rows, mon_rows, deg_rows, chk = [], [], [], []
    for city in CITIES:
        ee_m = DS / f"{city}_metrics.csv"
        ee_m = pd.read_csv(ee_m) if ee_m.exists() else None
        for key in P.RUN:
            d = load(city, key)
            if d is None:
                print(f"skip {city} {key}: no grid table")
                continue
            names = P.names_for(key)
            print(f"{city} {key}: {len(d)} rows")
            rows, mon = cv(d, key, names, rng)
            cv_rows += [dict(city=city, target=key, **r) for r in rows]
            mon_rows += [dict(city=city, target=key, **r) for r in mon]
            for f in FACTORS:
                res, ds = degradation(d, key, names, f)
                for m, s in res.items():
                    name = m if m == "bilinear" else f"{m}_residual"
                    deg_rows.append(dict(city=city, target=key, coarse_km=ds / 1000,
                                         fine_km=P.TARGETS[key]["coarse"] / 1000, model=name, **s))
                if f == 3 and ee_m is not None:
                    e = ee_m[(ee_m.target == key) & ee_m.test.str.startswith("degradation")]
                    for m_local, m_ee in [("rf", "rf_residual"), ("bilinear", "bilinear_baseline")]:
                        ee_row = e[e.model == m_ee]
                        if len(ee_row):
                            chk.append(dict(city=city, target=key, model=m_ee,
                                            skill_ee=float(ee_row.skill_1_minus_mse_over_var.iloc[0]),
                                            skill_local=res[m_local]["skill"],
                                            r_ee=float(ee_row.r.iloc[0]), r_local=res[m_local]["r"]))
    pd.DataFrame(cv_rows).to_csv(TAB / "model_cv.csv", index=False)
    pd.DataFrame(mon_rows).to_csv(TAB / "model_cv_monthly.csv", index=False)
    deg = pd.DataFrame(deg_rows)
    deg.to_csv(TAB / "model_degradation.csv", index=False)
    pd.DataFrame(chk).to_csv(TAB / "check_vs_ee.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(cv_rows).pivot_table(index=["city", "target"], columns="model", values="skill").round(2))
    print(deg.pivot_table(index=["city", "target", "coarse_km"], columns="model", values="skill").round(2))
    print(pd.DataFrame(chk).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
