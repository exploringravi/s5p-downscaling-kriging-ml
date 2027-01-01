"""Limassol walk check (Table A13).

Compares median ENVIwear PM2.5 per 100 m route pixel (21 May 2025 walk) with the
100 m NO2, CO and AOD summer maps (2019, 2022, 2025). Spearman rho with 2000
bootstrap resamples of pixels, on raw PM2.5 and on PM2.5 with a linear time trend
removed. Usage: python scripts/street_route_check.py <route_5s_record.csv>
"""
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from scipy.stats import spearmanr

route = pd.read_csv(sys.argv[1])
b = np.polyfit(route.t, route.PM25, 1)
route["PMres"] = route.PM25 - np.polyval(b, route.t)
print("PM2.5 trend, ug m-3 per 10 min:", round(b[0] * 600, 2))

rng = np.random.default_rng(1)
out = []
for per in ["summer2025", "summer2022", "summer2019"]:
    r = rasterio.open(f"S5P_downscaling/Limassol_{per}_downscaled.tif")
    xs, ys = transform("EPSG:4326", r.crs, route.lon.tolist(), route.lat.tolist())
    rows, cols = rasterio.transform.rowcol(r.transform, xs, ys)
    e = route.copy()
    e["row"], e["col"] = rows, cols
    A, names = r.read(), list(r.descriptions)
    for t in ["NO2", "AOD", "CO"]:
        e[t] = A[names.index(t)][rows, cols]
    e = e.replace(-9999, np.nan)
    g = (e.groupby(["row", "col"])
           .agg(PM25=("PM25", "median"), PMres=("PMres", "median"), n=("PM25", "size"),
                NO2=("NO2", "first"), AOD=("AOD", "first"), CO=("CO", "first"))
           .reset_index())
    g = g[g.n >= 5].dropna(subset=["NO2"])
    if per == "summer2025":
        g.to_csv("results/tables/street_route_pixels.csv", index=False)
    for t in ["NO2", "AOD", "CO"]:
        for y in ["PM25", "PMres"]:
            rho = spearmanr(g[y], g[t])[0]
            bs = []
            for _ in range(2000):
                s = g.iloc[rng.integers(0, len(g), len(g))]
                if s[t].nunique() > 2:
                    bs.append(spearmanr(s[y], s[t])[0])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            out.append(dict(period=per, target=t, pm=y, n_pix=len(g), n_points=int(g.n.sum()),
                            rho=round(rho, 2), lo=round(lo, 2), hi=round(hi, 2)))
pd.DataFrame(out).to_csv("results/tables/street_route_check.csv", index=False)
print(pd.DataFrame(out).to_string())
