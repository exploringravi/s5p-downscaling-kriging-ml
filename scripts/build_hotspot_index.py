"""
build_hotspot_index.py

Relative pollution hotspot index from the downscaled TROPOMI/MAIAC maps.
Replaces build_aqi_robust.py, build_aqi_epa.py and build_aqi_composite.py.

What changed and why
1. Input is S5P_downscaling/<City>_<period>_downscaled.tif. The
   *_biascorrected.tif files are not used: their offsets were station
   concentrations (ug m-3) subtracted from column densities (umol m-2, DU),
   computed partly from stations outside the map that were sampled as 0.
2. O3 is left out. The TROPOMI O3 product is a total column (about 300 DU)
   dominated by the stratosphere; it tracks latitude and season, not urban
   surface ozone. It is kept only as a sensitivity variant to show its effect.
3. SO2 is left out of the base index (block-CV skill 0.30 to 0.52, many
   values near or below zero) and kept as a sensitivity variant.
4. No health labels. Classes are pooled quintiles (Q1 lowest 20% to Q5
   highest 20%) of the index across all cities and both seasons. The index is
   relative: it ranks places against each other in this dataset and makes no
   claim about health risk or regulatory thresholds.
5. Resolution check: the same index is built from the native-resolution
   bands (<T>_coarse: 7 km TROPOMI, 1 km MAIAC) and compared with the 100 m
   index pixel by pixel.

Base weights keep the original relative weights of the remaining three
inputs: AOD 0.3, CO 0.2, NO2 0.2, rescaled to sum to 1.

Usage
  python scripts/build_hotspot_index.py [project_root]
Writes results/hotspot_index/:
  <City>_<period>_hotspot.tif (band 1 index 0-1, band 2 quintile 1-5)
  normalization_ranges.csv, quintile_breaks.csv, city_summary.csv,
  resolution_check.csv, sensitivity.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
IN_DIR = ROOT / "S5P_downscaling"
OUT = ROOT / "results" / "hotspot_index"
CITIES = ["Limassol", "Perugia", "Aachen"]
PERIODS = ["summer2025", "winter2025"]
NODATA = -9999.0
PCT = (2, 98)
HOT_PCT = 90  # within-city hotspot: top 10% of pixels

BASE = {"AOD": 0.3, "CO": 0.2, "NO2": 0.2}
VARIANTS = {
    "base (AOD 0.43, CO 0.29, NO2 0.29)": BASE,
    "equal weights": {"AOD": 1, "CO": 1, "NO2": 1},
    "without AOD": {"CO": 0.2, "NO2": 0.2},
    "without CO": {"AOD": 0.3, "NO2": 0.2},
    "without NO2": {"AOD": 0.3, "CO": 0.2},
    "plus SO2 (0.1)": {**BASE, "SO2": 0.1},
    "plus O3 total column (0.2)": {**BASE, "O3": 0.2},
}
ALL_BANDS = ["NO2", "CO", "SO2", "O3", "AOD"]


def read(city, period, suffix=""):
    with rasterio.open(IN_DIR / f"{city}_{period}_downscaled.tif") as src:
        names = list(src.descriptions)
        prof = src.profile
        out = {}
        for b in ALL_BANDS:
            a = src.read(names.index(b + suffix) + 1).astype("float64")
            a[a == NODATA] = np.nan
            out[b] = a if np.isfinite(a).any() else None
    return out, prof


def ranges(data):
    lo, hi = {}, {}
    for b in ALL_BANDS:
        v = np.concatenate([d[b][np.isfinite(d[b])] for d in data.values() if d[b] is not None])
        lo[b], hi[b] = np.percentile(v, PCT[0]), np.percentile(v, PCT[1])
    return lo, hi


def index(d, w, lo, hi):
    num = np.zeros_like(d["NO2"])
    den = np.zeros_like(d["NO2"])
    valid = np.ones_like(d["NO2"], dtype=bool)
    for b, wt in w.items():
        if d[b] is None:
            continue
        n = np.clip((d[b] - lo[b]) / (hi[b] - lo[b]), 0, 1)
        valid &= np.isfinite(n)
        num += wt * np.nan_to_num(n)
        den += wt
    out = num / den
    out[~valid] = np.nan
    return out


def jaccard(a, b):
    return np.sum(a & b) / max(1, np.sum(a | b))


def hot(x):
    return x >= np.nanpercentile(x, HOT_PCT)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fine, prof = {}, {}
    native = {}
    for c in CITIES:
        for p in PERIODS:
            fine[(c, p)], prof[(c, p)] = read(c, p)
            native[(c, p)], _ = read(c, p, "_coarse")
    lo, hi = ranges(fine)
    pd.DataFrame({"pollutant": ALL_BANDS, "p2": [lo[b] for b in ALL_BANDS],
                  "p98": [hi[b] for b in ALL_BANDS],
                  "base_weight": [BASE.get(b, 0) / sum(BASE.values()) for b in ALL_BANDS]}
                 ).to_csv(OUT / "normalization_ranges.csv", index=False)

    # base index and pooled quintiles
    idx = {k: index(d, BASE, lo, hi) for k, d in fine.items()}
    pooled = np.concatenate([v[np.isfinite(v)] for v in idx.values()])
    qb = np.percentile(pooled, [0, 20, 40, 60, 80, 100])
    pd.DataFrame({"quintile": [f"Q{i}" for i in range(1, 6)], "lo": qb[:-1], "hi": qb[1:]}
                 ).to_csv(OUT / "quintile_breaks.csv", index=False)

    rows, res_rows, sens_rows = [], [], []
    for (c, p), v in idx.items():
        q = (np.digitize(v, qb[1:-1]) + 1).astype("float64")
        q[~np.isfinite(v)] = np.nan
        pr = prof[(c, p)].copy()
        pr.update(count=2, dtype="float32", nodata=NODATA)
        with rasterio.open(OUT / f"{c}_{p}_hotspot.tif", "w", **pr) as dst:
            dst.write(np.where(np.isfinite(v), v, NODATA).astype("float32"), 1)
            dst.write(np.where(np.isfinite(q), q, NODATA).astype("float32"), 2)
            dst.set_band_description(1, "hotspot_index_0to1")
            dst.set_band_description(2, "pooled_quintile_1to5")
        f = np.isfinite(v)
        rows.append(dict(city=c, period=p, n_pixels=int(f.sum()), mean=np.nanmean(v),
                         p10=np.nanpercentile(v, 10), p90=np.nanpercentile(v, 90),
                         **{f"share_Q{i}": float(np.mean(q[f] == i)) for i in range(1, 6)}))

        # resolution check: same index from native-resolution bands
        vn = index(native[(c, p)], BASE, lo, hi)
        m = np.isfinite(v) & np.isfinite(vn)
        qn = np.digitize(vn[m], qb[1:-1]) + 1
        hv, hn = hot(np.where(m, v, np.nan)), hot(np.where(m, vn, np.nan))
        res_rows.append(dict(city=c, period=p,
                             n_native_cells_NO2=int(np.unique(np.round(native[(c, p)]["NO2"][m], 6)).size),
                             pearson_r=stats.pearsonr(v[m], vn[m])[0],
                             r2=stats.pearsonr(v[m], vn[m])[0] ** 2,
                             share_var_within_native=1 - stats.pearsonr(v[m], vn[m])[0] ** 2,
                             same_quintile=float(np.mean(q[m] == qn)),
                             hotspot_jaccard=jaccard(hv & m, hn & m)))

        # sensitivity: each variant vs base, within city-season
        for name, w in VARIANTS.items():
            vv = index(fine[(c, p)], w, lo, hi)
            mm = np.isfinite(v) & np.isfinite(vv)
            sens_rows.append(dict(city=c, period=p, variant=name, mean=np.nanmean(vv[mm]),
                                  spearman_vs_base=stats.spearmanr(v[mm], vv[mm])[0],
                                  hotspot_jaccard_vs_base=jaccard(hot(np.where(mm, v, np.nan)) & mm,
                                                                  hot(np.where(mm, vv, np.nan)) & mm)))

    summ = pd.DataFrame(rows)
    sens = pd.DataFrame(sens_rows)
    # city-season ranking per variant (1 = highest mean index)
    sens["rank_of_6"] = sens.groupby("variant")["mean"].rank(ascending=False).astype(int)
    summ.to_csv(OUT / "city_summary.csv", index=False)
    pd.DataFrame(res_rows).to_csv(OUT / "resolution_check.csv", index=False)
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    pd.set_option("display.width", 220)
    for name, df in [("summary", summ), ("resolution", pd.DataFrame(res_rows)), ("sensitivity", sens)]:
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
