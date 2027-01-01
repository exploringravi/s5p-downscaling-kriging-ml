"""
export_tables.py

All remaining Earth Engine work for the review, in three small jobs. Model
comparison, ablation, multi-scale degradation, monthly scores and bootstrap
confidence intervals are then done locally by extra_analysis.py, so they cost
no Earth Engine quota.

Jobs
  grid      One table per city and target: every native-grid pixel of the
            training domain, per month of 2025, with all predictors, the
            observed target, land fraction, block fold and pixel centre.
            15 table exports. This replaces separate EE runs per model,
            per ablation and per degradation scale.
  stations  The 100 m downscaled value and the native value at each EEA
            station in the training domain, summer and winter 2025.
            6 table exports. Replaces export_domain_maps.py, which would
            have computed full 100 m maps over 200 to 240 km boxes.
  years     Downscaled city maps for summer and winter of YEARS (default
            2019 and 2022), same bands and file names as s5p_pipeline.py
            step 4. 12 image exports, city boundary only. Used for the
            cross-year texture check.

Uses the saved v2 sample and static assets. Nothing from steps 1 to 3 is
rebuilt. Training a Random Forest on a saved sample table is a small part of
each job; the cost is in computing predictors, which every job keeps to the
smallest area it needs.

Run from the project folder (PROJECT in config.py sets the account):
  python scripts/export_tables.py grid stations years     all jobs
  python scripts/export_tables.py stations                one job
Then: python scripts/download_drive.py
      python scripts/extra_analysis.py
      python scripts/validate_stations.py . _points
      python scripts/texture_diagnostics.py . years
Finished exports are skipped on rerun (same done log as the pipeline).
"""

import sys
from pathlib import Path

import ee
import pandas as pd

import s5p_pipeline as P
from config import CITIES, DRIVE_FOLDER, PROJECT

YEARS = [2019, 2022]
STATION_PERIODS = {"summer2025": ("2025-06-01", "2025-09-01"),
                   "winter2025": ("2025-12-01", "2026-03-01")}
NODATA = -9999


def rf_for(c, key):
    names = P.names_for(key)
    fc = (ee.FeatureCollection(c.samples_id(key, P.TARGETS[key]["coarse"]))
          .filter(ee.Filter.notNull(names + ["target"])))
    return P.train(fc, names)


# ------------------------------------------------------------------ grid
def grid_table(c, key):
    """Every native pixel of the domain, every month. No land mask and no
    detrending here: both are applied locally, so one table serves every
    model, ablation and degradation scale."""
    cs = P.TARGETS[key]["coarse"]
    names = P.names_for(key)
    xy = ee.Image.pixelCoordinates(ee.Projection(P.CRS))
    land = c.static_at(cs).select("land").rename("land_frac")
    parts = []
    for m in P.MONTHS:
        start, end = P.month_range(m)
        img = (P.predictors(c, start, end, cs).select(names)
               .addBands(P.target_at(c, key, start, end, cs))
               .addBands(land).addBands(P.block_fold()).addBands(xy)
               .unmask(NODATA, False))
        fc = img.sample(region=c.domain, projection=P.proj(cs), scale=cs,
                        tileScale=16, geometries=False, dropNulls=False)
        parts.append(fc.map(lambda f, m=m: f.set("month", m)))
    return ee.FeatureCollection(parts).flatten()


def job_grid(cities):
    tasks = []
    for c in cities:
        for key in P.RUN:
            tasks.append(P.submit(ee.batch.Export.table.toDrive, f"{c.name}_{key}_grid",
                                  collection=grid_table(c, key), folder=DRIVE_FOLDER,
                                  fileFormat="CSV"))
    return tasks


# ------------------------------------------------------------------ stations
def station_points(name):
    files = sorted(Path("eea_obs").glob(f"{name}_obs*.csv"))
    if not files:
        sys.exit(f"No eea_obs/{name}_obs*.csv. Run eea_download.py first.")
    st = (pd.concat([pd.read_csv(f, usecols=["station_id", "lon", "lat"]) for f in files])
          .drop_duplicates("station_id"))
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"station_id": r.station_id})
                                 for r in st.itertuples()])


def job_stations(cities):
    tasks = []
    for c in cities:
        pts = station_points(c.name).filterBounds(c.domain)
        rfs = {key: rf_for(c, key) for key in P.RUN}
        for p, (start, end) in STATION_PERIODS.items():
            img = ee.Image.cat([P.downscale(c, key, rfs[key], start, end).select([key, f"{key}_coarse"])
                                for key in P.RUN])
            fc = img.reduceRegions(collection=pts, reducer=ee.Reducer.first(),
                                   scale=P.FINE, crs=P.CRS, tileScale=4)
            tasks.append(P.submit(ee.batch.Export.table.toDrive, f"{c.name}_{p}_stations",
                                  collection=fc, folder=DRIVE_FOLDER, fileFormat="CSV",
                                  selectors=["station_id"] + [b for k in P.RUN for b in (k, f"{k}_coarse")]))
    return tasks


# ------------------------------------------------------------------ years
def job_years(cities):
    tasks = []
    periods = {}
    for y in YEARS:
        periods[f"summer{y}"] = (f"{y}-06-01", f"{y}-09-01")
        periods[f"winter{y}"] = (f"{y}-12-01", f"{y + 1}-03-01")
    for c in cities:
        rfs = {key: rf_for(c, key) for key in P.RUN}
        for p, (start, end) in periods.items():
            img = ee.Image.cat([P.downscale(c, key, rfs[key], start, end) for key in P.RUN])
            tasks.append(P.submit(ee.batch.Export.image.toDrive, f"{c.name}_{p}_downscaled",
                                  image=img.clipToCollection(c.fc).toFloat().unmask(NODATA),
                                  folder=DRIVE_FOLDER, region=c.region, crs=P.CRS, scale=P.FINE,
                                  maxPixels=int(1e10)))
    return tasks


JOBS = {"grid": job_grid, "stations": job_stations, "years": job_years}


def main():
    jobs = sys.argv[1:] or list(JOBS)
    bad = set(jobs) - set(JOBS)
    if bad:
        sys.exit(f"Unknown job {sorted(bad)}. Options: {list(JOBS)}")
    ee.Initialize(project=PROJECT)
    P.log(f"export_tables: project {PROJECT}, jobs {jobs}")
    cities = [P.City(n) for n in CITIES]
    tasks = []
    for j in jobs:
        tasks += JOBS[j](cities)
    P.wait(tasks)
    P.log(f"export_tables done. Download '{DRIVE_FOLDER}', then run extra_analysis.py.")


if __name__ == "__main__":
    main()
