"""
site_means.py

Period means of verified NO2 at every EEA site, including passive samplers.
Each record is weighted by the part of its exposure that lies in the period.
Coverage is the sum of those parts divided by the length of the period.

Reads   eea_obs/raw*/<ISO>/*.parquet           (eea_download.py)
        eea_obs/no2_sites.csv                  sites of the three cities
        eea_obs/region_sites.csv               sites of the two test regions
Writes  eea_obs/no2_site_means.csv, eea_obs/region_site_means.csv

Usage: python scripts/site_means.py [project_root]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
O = ROOT / "eea_obs"
ISO = {"Germany": "DE", "Belgium": "BE", "Netherlands": "NL", "Luxembourg": "LU",
       "Italy": "IT", "Cyprus": "CY", "France": "FR"}
PERIODS = {f"annual{y}": (f"{y}-01-01", f"{y + 1}-01-01") for y in (2019, 2022, 2025)}
NO2, VERIFIED = 8, 1                      # EEA codes


def read(f):
    d = pd.read_parquet(f)
    d = d[(d.Validity > 0) & (d.Pollutant.astype(int) == NO2) & (d.Verification == VERIFIED)]
    d = d.assign(s=pd.to_datetime(d.Start), e=pd.to_datetime(d.End), v=d.Value.astype(float))
    return d[d.v >= 0]


def means(sites):
    sites = sites[sites.Country.isin(ISO)]            # Turkiye: inside the Limassol box, no verified data here
    files = {iso: sorted(O.glob(f"raw*/{iso}/*.parquet")) for iso in {ISO[c] for c in sites.Country}}
    rows = []
    for r in sites.itertuples():
        for f in files[ISO[r.Country]]:
            if r.station_id not in f.name:
                continue
            d = read(f)
            for p, (a, b) in PERIODS.items():
                a, b = pd.Timestamp(a), pd.Timestamp(b)
                w = d[(d.e > a) & (d.s < b)]
                if w.empty:
                    continue
                days = (w.e.clip(upper=b) - w.s.clip(lower=a)).dt.total_seconds() / 86400
                if days.sum() > 0:
                    rows.append(dict(station_id=r.station_id, file=f.name, agg=str(w.AggType.iloc[0]), period=p,
                                     mean=(w.v * days).sum() / days.sum(), cover=days.sum() / (b - a).days, n=len(w)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name in ("no2", "region"):
        t = means(pd.read_csv(O / f"{name}_sites.csv").drop_duplicates("station_id"))
        out = O / ("no2_site_means.csv" if name == "no2" else "region_site_means.csv")
        t.to_csv(out, index=False)
        print(out.name, t.station_id.nunique(), "sites", len(t), "rows")
