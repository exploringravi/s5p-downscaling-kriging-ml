"""
station_bootstrap_blocks.py

Station check with spatial blocks. Same station means as
station_bootstrap.py, but the paired bootstrap of rho_100m minus rho_native
resamples 30 km blocks of stations (ETRS89-LAEA), so nearby stations are
drawn together. Also reports the independent-station interval for
comparison.

Usage: python scripts/station_bootstrap_blocks.py [project_root]
Writes results/tables/station_rho_difference_blocks.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
PERIODS = {"summer2025": ("2025-06-01", "2025-09-01"), "winter2025": ("2025-12-01", "2026-03-01")}
OBS = {"NO2": "NO2", "CO": "CO", "SO2": "SO2", "O3": "O3", "AOD": "PM2.5"}
N_BOOT, MIN_ST, BLOCK = 2000, 10, 30000.0


def rho_rows(x, y):
    rx, ry = stats.rankdata(x, axis=1), stats.rankdata(y, axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return (rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))


def station_blocks():
    meta = pd.read_csv(ROOT / "eea_obs" / "metadata.csv", low_memory=False,
                       usecols=["Air Quality Station EoI Code", "Longitude", "Latitude"])
    meta = meta.dropna().drop_duplicates("Air Quality Station EoI Code")
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tf.transform(meta.Longitude.to_numpy(), meta.Latitude.to_numpy())
    blk = (np.floor(np.asarray(x) / BLOCK).astype(int).astype(str) + "_"
           + np.floor(np.asarray(y) / BLOCK).astype(int).astype(str))
    return dict(zip(meta["Air Quality Station EoI Code"], blk))


def main():
    rng = np.random.default_rng(42)
    blocks = station_blocks()
    rows = []
    for city in ["Limassol", "Perugia", "Aachen"]:
        obs = pd.concat([pd.read_csv(f, usecols=["station_id", "time", "pollutant", "value"])
                         for f in sorted((ROOT / "eea_obs").glob(f"{city}_obs*.csv"))])
        obs["time"] = pd.to_datetime(obs.time, utc=True)
        obs = obs[obs.value >= 0]
        end = obs.time.max()
        for p, (a, b) in PERIODS.items():
            t0, t1 = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
            days = max(1.0, (min(t1, end + pd.Timedelta(hours=1)) - t0) / pd.Timedelta(days=1))
            pts = pd.read_csv(ROOT / "S5P_downscaling" / f"{city}_{p}_stations.csv").replace(-9999, np.nan)
            win = obs[(obs.time >= t0) & (obs.time < t1)]
            for t, sp in OBS.items():
                w = win[win.pollutant == sp]
                daily = w.groupby(["station_id", w.time.dt.floor("D")]).value.mean()
                g = daily.groupby(level=0)
                m = pd.DataFrame({"obs": g.mean(), "n": g.size()})
                m = m[m.n >= 0.5 * days]
                d = pts.merge(m, left_on="station_id", right_index=True).dropna(subset=[t, f"{t}_coarse", "obs"])
                if len(d) < MIN_ST:
                    continue
                d["blk"] = d.station_id.map(blocks).fillna(d.station_id)
                o, f, c = d.obs.to_numpy(), d[t].to_numpy(), d[f"{t}_coarse"].to_numpy()
                # independent stations
                i = rng.integers(0, len(d), (N_BOOT, len(d)))
                di = rho_rows(f[i], o[i]) - rho_rows(c[i], o[i])
                # 30 km blocks of stations: draw blocks, keep all their stations
                ub = d.blk.unique()
                members = [np.flatnonzero(d.blk.to_numpy() == u) for u in ub]
                diffs = []
                for _ in range(N_BOOT):
                    pick = rng.integers(0, len(ub), len(ub))
                    idx = np.concatenate([members[k] for k in pick])
                    if len(np.unique(idx)) < 4:
                        continue
                    diffs.append(stats.spearmanr(f[idx], o[idx])[0] - stats.spearmanr(c[idx], o[idx])[0])
                diffs = np.array(diffs)
                r100, rnat = stats.spearmanr(f, o)[0], stats.spearmanr(c, o)[0]
                rows.append(dict(city=city, period=p, target=t, n=len(d), n_blocks=len(ub),
                                 rho_100m=r100, rho_native=rnat, d_rho=r100 - rnat,
                                 lo_indep=np.nanpercentile(di, 2.5), hi_indep=np.nanpercentile(di, 97.5),
                                 lo_block=np.nanpercentile(diffs, 2.5), hi_block=np.nanpercentile(diffs, 97.5)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "station_rho_difference_blocks.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
