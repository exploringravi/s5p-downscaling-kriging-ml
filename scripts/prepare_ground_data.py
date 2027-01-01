"""
prepare_ground_data.py

Builds the input of ground_tests.py from the Earth Engine exports and the EEA
annual means. The result is already in data/ground_test/, so this script is
only needed after a new export.

Reads
  eea_obs/no2_site_means.csv, region_site_means.csv   period means (site_means.py)
  eea_obs/no2_sites.csv, region_sites.csv             site lists
  S5P_downscaling/<region>_annual<year>_no2sites.csv  map values at the sites
  S5P_downscaling/<region>_static_no2sites.csv        static layers at the sites
  S5P_downscaling/<region>_NO2_grid[<year>].csv       monthly 7 km fields
Rules
  coverage of at least 75% of the year; hourly records before daily records
  before passive samplers when a site has more than one; in the two test
  regions, sites at the same coordinates are averaged and sites that belong
  to the Aachen list are dropped.
"""
import numpy as np
import pandas as pd

import ground_common as G

O, S = G.ROOT / "eea_obs", G.ROOT / "S5P_downscaling"
MIN_COVER = 0.75
META = ["region", "station_id", "country", "station_type", "lon", "lat"]


def main():
    G.DATA.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(O / "no2_sites.csv").drop_duplicates(["city", "station_id"])
    b = pd.read_csv(O / "region_sites.csv")
    info = pd.concat([a, b]).rename(columns={"city": "region", "Country": "country"})[META]
    means = pd.read_csv(O / "no2_site_means.csv")
    extra = pd.read_csv(O / "region_site_means.csv")
    means = pd.concat([means, extra[~extra.station_id.isin(means.station_id)]])
    aachen = set(a[a.city == "Aachen"].station_id)

    out = []
    for region in ["Aachen", "Perugia", "Luxembourg", "Flanders"]:
        built = pd.read_csv(S / f"{region}_static_no2sites.csv").replace(-9999, np.nan)[["station_id", "built_frac_1km"]]
        for year in G.YEARS:
            m = means[(means.period == f"annual{year}") & (means.cover >= MIN_COVER)].copy()
            m["rank"] = m["agg"].map({"hour": 0, "day": 1, "var": 2})
            m["cover"] = m.cover.clip(upper=1)
            m = (m.sort_values(["rank", "cover"], ascending=[True, False]).drop_duplicates("station_id")
                 [["station_id", "mean", "agg", "cover"]].rename(columns={"mean": "obs"}))
            d = (pd.read_csv(S / f"{region}_annual{year}_no2sites.csv").replace(-9999, np.nan)
                 .merge(m, on="station_id").merge(info[info.region == region], on="station_id")
                 .dropna(subset=["NO2", "NO2_coarse"]))
            if region in ("Luxembourg", "Flanders"):
                d = d[~d.station_id.isin(aachen)]
                d = d.assign(obs=d.groupby(["lon", "lat"]).obs.transform("mean")).drop_duplicates(["lon", "lat"])
            d = d.merge(built, on="station_id").assign(year=year)
            out.append(d.rename(columns={"NO2": "rf_no2", "NO2_coarse": "native_no2", "CO": "rf_co",
                                         "built_frac_1km": "built_1km"})
                       [["region", "year"] + META[1:] + ["obs", "agg", "cover", "rf_no2", "native_no2", "rf_co", "built_1km"]])
            g = pd.read_csv(S / f"{region}_NO2_grid{'' if year == 2025 else year}.csv", usecols=["x", "y", "month", "target"])
            g.replace(-9999, np.nan)[["x", "y", "month", "target"]].to_csv(G.DATA / f"grid_{region}_{year}.csv.gz", index=False,
                                                                      compression=dict(method="gzip", mtime=0))
    t = pd.concat(out, ignore_index=True)
    t.to_csv(G.DATA / "sites.csv", index=False)
    print(t.groupby(["region", "year"]).size().to_string())


if __name__ == "__main__":
    main()
