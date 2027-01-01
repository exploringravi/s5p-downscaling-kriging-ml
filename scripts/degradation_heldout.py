"""
degradation_heldout.py

Spatially held-out degradation test (Random Forest only). For each of the 5
block folds, the model is trained only on coarse cells that contain no fine
cell of the held-out fold, then predicts the fine cells of that fold. So no
evaluated fine cell contributed to any training target. Residual correction
and bilinear interpolation use the coarse observations, as in the main test.
Reports RMSE relative to bilinear (%) with a 1000-resample paired block bootstrap.

Usage: python scripts/degradation_heldout.py CITY KEY FACTOR
Appends to results/tables/degradation_heldout.csv
"""
import sys, types
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
sys.modules.setdefault("ee", types.ModuleType("ee"))
import s5p_pipeline as P
from kriging import to_fine

DS = Path("S5P_downscaling"); OUT = Path("results/tables/degradation_heldout.csv")
CAP = P.MAX_SAMPLES_PER_MONTH

def main(city, key, factor):
    names = P.names_for(key); cs = P.TARGETS[key]["coarse"]; ds = cs * factor
    d = pd.read_csv(DS / f"{city}_{key}_grid.csv").drop(columns=["system:index", ".geo"], errors="ignore").replace(-9999, np.nan)
    d["ix"] = np.floor(d.x / cs).astype(int); d["iy"] = np.floor(d.y / cs).astype(int)
    bx = np.floor(d.x / P.BLOCK).astype(int); by = np.floor(d.y / P.BLOCK).astype(int)
    d["block"] = bx.astype(str) + "_" + by.astype(str)
    d["fold"] = (bx * 7 + by * 13) % P.K
    d["cx"], d["cy"] = d.ix // factor, d.iy // factor
    agg = d.groupby(["month", "cx", "cy"])[names + ["target", "land_frac"]].mean().reset_index()
    mu_d = agg.groupby("month").target.mean()
    det = P.TARGETS[key].get("detrend", False)
    ev = d[(d.land_frac >= P.LAND_MIN)].dropna(subset=names)
    cellfolds = d.groupby(["cx", "cy"]).fold.agg(set)
    O, R, B, BL = [], [], [], []
    for k in range(P.K):
        bad = {c for c, s in cellfolds.items() if k in s}
        tr = agg[(agg.land_frac >= P.LAND_MIN) & agg.target.notna()].dropna(subset=names)
        tr = tr[[ (a, b) not in bad for a, b in zip(tr.cx, tr.cy)]]
        tr = pd.concat([g.sample(min(len(g), CAP), random_state=int(m)) for m, g in tr.groupby("month")])
        y = (tr.target - tr.month.map(mu_d)).to_numpy() if det else tr.target.to_numpy()
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_samples=0.7,
                                   max_features="sqrt", n_jobs=-1, random_state=42).fit(tr[names], y)
        for month, dm in ev[ev.fold == k].groupby("month"):
            am = agg[agg.month == month]
            # model prediction for all evaluation-month pixels in cells touching fold k,
            # so each coarse cell mean uses its full set of land pixels
            cells = set(zip(dm.cx, dm.cy))
            full = ev[(ev.month == month) & np.array([(a, b) in cells for a, b in zip(ev.cx, ev.cy)])]
            pc_full = rf.predict(full[names]) + (mu_d.loc[month] if det else 0)
            pa = pd.DataFrame({"cx": full.cx.to_numpy(), "cy": full.cy.to_numpy(), "p": pc_full}).groupby(["cx", "cy"]).p.mean()
            r_cell = (am.set_index(["cx", "cy"]).target - pa).dropna()
            if r_cell.empty: continue
            ci = np.array(r_cell.index.tolist())
            # residual surface from all available cell residuals; cells without a prediction use the nearest one
            resid = to_fine(r_cell.to_numpy(), ci[:, 0], ci[:, 1], dm.x.to_numpy(), dm.y.to_numpy(), ds)
            pc = rf.predict(dm[names]) + (mu_d.loc[month] if det else 0)
            bil = to_fine(am.target.to_numpy(), am.cx.to_numpy(), am.cy.to_numpy(), dm.x.to_numpy(), dm.y.to_numpy(), ds)
            keep = dm.target.notna().to_numpy()
            O.append(dm.target.to_numpy()[keep]); R.append((pc + resid)[keep]); BL.append(bil[keep]); B.append(dm.block.to_numpy()[keep])
    o, r, bl, b = map(np.concatenate, (O, R, BL, B))
    ok = np.isfinite(o) & np.isfinite(r) & np.isfinite(bl); o, r, bl, b = o[ok], r[ok], bl[ok], b[ok]
    ub, inv = np.unique(b, return_inverse=True)
    rng = np.random.default_rng(42)
    cnt = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=1000)
    n = np.bincount(inv, minlength=len(ub)).astype(float)
    s_r = np.bincount(inv, (r - o) ** 2, len(ub)); s_b = np.bincount(inv, (bl - o) ** 2, len(ub))
    rel_b = (np.sqrt(cnt @ s_r / (cnt @ n)) / np.sqrt(cnt @ s_b / (cnt @ n)) - 1) * 100
    rel = (np.sqrt(np.mean((r - o) ** 2)) / np.sqrt(np.mean((bl - o) ** 2)) - 1) * 100
    row = pd.DataFrame([dict(city=city, target=key, factor=factor, rel_pct=rel, lo=np.percentile(rel_b, 2.5),
                             hi=np.percentile(rel_b, 97.5), n_pixels=len(o), n_blocks=len(ub))])
    row.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(row.round(2).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
