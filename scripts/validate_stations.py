"""
validate_stations.py

Agreement of the downscaled maps with automatic stations, by city and season.

Design
1. No bias, MAE or RMSE. Satellite columns (umol m-2, mmol m-2, DU) and AOD
   cannot be subtracted from surface concentrations (ug m-3, mg m-3). Only
   unit-free agreement is reported: Pearson r and Spearman rho across stations.
2. Each station is compared against two map values: the 100 m downscaled
   value and the native 7 km (1 km for AOD) value at the same point. The
   difference in r is the direct test of whether the 100 m detail improves
   agreement with ground truth.
3. Station means are means of daily means and need valid data on at least
   50% of days in the period. Negative
   readings are dropped.
4. Station type (traffic, background, industrial) is kept so traffic sites
   can be split out.
5. The winter period (Dec to Feb) needs observations in the following year.
   If the observation file stops before the period ends, the row is flagged
   with the share of the period actually covered.

No output from this script is used to adjust any map.

Usage
  python scripts/validate_stations.py [project_root] [map_suffix]
Writes
  results/station_validation.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OBS_DIR = ROOT / "eea_obs"
MAP_DIR = ROOT / "S5P_downscaling"
# "_points": use the station values from export_tables.py stations (full
# 200 to 240 km training domain). "_domain": full-domain rasters from the
# older export_domain_maps.py. Empty: the city-boundary maps.
MAP_SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""
OUT_DIR = ROOT / "results"
CITIES = ["Limassol", "Perugia", "Aachen"]
PERIODS = {"summer2025": ("2025-06-01", "2025-09-01"),
           "winter2025": ("2025-12-01", "2026-03-01")}
RUN = ["NO2", "CO", "SO2", "O3", "AOD"]
OBS_POLLUTANT = {"NO2": "NO2", "CO": "CO", "SO2": "SO2", "O3": "O3", "AOD": "PM2.5"}
MIN_COVERAGE = 0.5
MIN_STATIONS = 5


def sample(tif, lon, lat):
    """Sample every band at station points. Points outside the raster extent
    get NaN. The Drive exports carry no nodata tag, so rasterio would return 0
    for such points; v1/v2 counted those zeros as map values (85 of 89 Aachen
    stations). Both the extent check and the -9999 fill are applied here."""
    with rasterio.open(tif) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = tr.transform(lon, lat)
        b = src.bounds
        inside = (xs >= b.left) & (xs < b.right) & (ys > b.bottom) & (ys <= b.top)
        vals = np.full((len(xs), src.count), np.nan)
        if inside.any():
            got = np.array(list(src.sample(zip(xs[inside], ys[inside])))).astype("float64")
            got[got == -9999] = np.nan
            vals[inside] = got
        return pd.DataFrame(vals, columns=list(src.descriptions))


def corr(x, y):
    if len(x) < MIN_STATIONS or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan
    r = stats.pearsonr(x, y)[0]
    rho, p = stats.spearmanr(x, y)
    return r, rho, p


def main():
    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    for city in CITIES:
        files = sorted(OBS_DIR.glob(f"{city}_obs*.csv"))
        obs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        obs["time"] = pd.to_datetime(obs.time, utc=True)
        obs = obs[obs.value >= 0]
        obs_end = obs.time.max()
        st = obs.drop_duplicates("station_id")[["station_id", "lon", "lat", "station_type"]].reset_index(drop=True)
        for period, (start, end) in PERIODS.items():
            if MAP_SUFFIX == "_points":
                # station values sampled in Earth Engine by export_tables.py stations
                pts = pd.read_csv(MAP_DIR / f"{city}_{period}_stations.csv").replace(-9999, np.nan)
                vals = st[["station_id"]].merge(pts, on="station_id", how="left")
            else:
                tif = MAP_DIR / f"{city}_{period}_downscaled{MAP_SUFFIX}.tif"
                vals = sample(tif, st.lon.to_numpy(), st.lat.to_numpy())
                vals["station_id"] = st.station_id
            t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
            covered_end = min(t1, obs_end + pd.Timedelta(hours=1))
            period_cover = max(0.0, (covered_end - t0) / (t1 - t0))
            days_avail = max(1.0, (covered_end - t0) / pd.Timedelta(days=1))
            win = obs[(obs.time >= t0) & (obs.time < t1)]
            for t in RUN:
                w = win[win.pollutant == OBS_POLLUTANT[t]]
                # daily means first, so hourly and daily (PM2.5) records weigh the same
                daily = w.groupby(["station_id", w.time.dt.floor("D")]).value.mean()
                g = daily.groupby(level=0)
                m = pd.DataFrame({"obs": g.mean(), "n_days": g.size()})
                m = m[m.n_days >= MIN_COVERAGE * days_avail]
                d = (vals[["station_id", t, f"{t}_coarse"]].merge(m, left_on="station_id", right_index=True)
                     .merge(st[["station_id", "station_type"]], on="station_id").dropna(subset=[t, f"{t}_coarse", "obs"]))
                for subset, dd in [("all", d), ("traffic", d[d.station_type == "traffic"]),
                                   ("non-traffic", d[d.station_type != "traffic"])]:
                    if subset != "all" and len(dd) < MIN_STATIONS:
                        continue
                    r_f, rho_f, p_f = corr(dd[t].to_numpy(), dd.obs.to_numpy())
                    r_c, rho_c, p_c = corr(dd[f"{t}_coarse"].to_numpy(), dd.obs.to_numpy())
                    rows.append(dict(city=city, period=period, target=t, station_pollutant=OBS_POLLUTANT[t],
                                     subset=subset, n_stations=len(dd),
                                     n_distinct_coarse=int(dd[f"{t}_coarse"].round(6).nunique()),
                                     r_100m=r_f, rho_100m=rho_f, p_rho_100m=p_f,
                                     r_native=r_c, rho_native=rho_c, p_rho_native=p_c,
                                     period_obs_coverage=round(period_cover, 3)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / f"station_validation{MAP_SUFFIX}.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
