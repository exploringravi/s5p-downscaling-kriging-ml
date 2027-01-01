"""
export_sites.py

Map values and static layers at every NO2 site of the three cities
(eea_obs/no2_sites.csv), for 2025, 2022 and 2019. Uses the saved samples and
static assets of s5p_pipeline.py.

Usage: python scripts/export_sites.py      then python scripts/download_drive.py
"""
from pathlib import Path

import ee
import pandas as pd

import export_tables as X
import s5p_pipeline as P
from config import CITIES, DRIVE_FOLDER, PROJECT

ROOT = Path(__file__).resolve().parents[1]
PERIODS = {f"annual{y}": (f"{y}-01-01", f"{y + 1}-01-01") for y in (2019, 2022, 2025)}
KEYS = ("NO2", "CO")


def export(c, sites):
    """Submits the site tables of one region."""
    points = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"station_id": r.station_id})
        for r in sites[sites.city == c.name].itertuples()]).filterBounds(c.domain)
    opts = dict(reducer=ee.Reducer.first(), scale=P.FINE, crs=P.CRS, tileScale=4)
    rf = {k: X.rf_for(c, k) for k in KEYS}
    tasks = []
    for p, (a, b) in PERIODS.items():
        img = ee.Image.cat([P.downscale(c, k, rf[k], a, b) for k in KEYS])
        tasks.append(P.submit(ee.batch.Export.table.toDrive, f"{c.name}_{p}_no2sites",
                              collection=img.reduceRegions(collection=points, **opts),
                              folder=DRIVE_FOLDER, fileFormat="CSV",
                              selectors=["station_id"] + [x for k in KEYS for x in (k, f"{k}_resid", f"{k}_coarse")]))
    tasks.append(P.submit(ee.batch.Export.table.toDrive, f"{c.name}_static_no2sites",
                          collection=c.static100().reduceRegions(collection=points, **opts),
                          folder=DRIVE_FOLDER, fileFormat="CSV"))
    return tasks


if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    table = pd.read_csv(ROOT / "eea_obs" / "no2_sites.csv")
    P.wait([t for n in CITIES for t in export(P.City(n), table)])
