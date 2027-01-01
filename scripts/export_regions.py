"""
export_regions.py

The two test regions, Luxembourg and Flanders (Section 3.7 of the paper).
NO2 and CO only, with the same pipeline functions and settings as the three
cities: static layers, training samples, map values at the sites, and the
7 km tables for the degradation test.

The regions were chosen by one criterion, the number of NO2 sites that share
a 7 km cell with another site and reported in 2025. The boxes and the four
tests were fixed before this script was run (docs/frozen_test_plan.md).

Usage: python scripts/export_regions.py    then python scripts/download_drive.py
"""
from pathlib import Path

import ee
import pandas as pd

import export_tables as X
import s5p_pipeline as P
from config import DRIVE_FOLDER, PROJECT
from export_sites import export

ROOT = Path(__file__).resolve().parents[1]
P.RUN = ["NO2", "CO"]
P.TILE_SIZE = 70000
BOX = {"Luxembourg": (4018000, 4221000, 2772000, 2975000),      # xmin, xmax, ymin, ymax in EPSG:3035
       "Flanders": (3738000, 3941000, 3038000, 3241000)}


class Region(P.City):
    """A rectangular domain without a city boundary."""

    def __init__(self, name):
        self.name = name
        x0, x1, y0, y1 = BOX[name]
        self.domain = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=P.CRS, geodesic=False)
        self.tiles = P.tile_rects(x0, x1, y0, y1, P.TILE_SIZE, P.CRS, overlap=P.TILE_OVERLAP)
        ids = lambda g: [f"{P.USER}s5p_static100{g}_{P.VERSION}_{name}_t{i}" for i in range(len(self.tiles))]
        self.static_a_tiles, self.static_b_tiles, self.static_c_tiles = ids("a"), ids("b"), ids("c")
        self.static_1k = f"{P.USER}s5p_static1k_{P.VERSION}_{name}"


def main():
    ee.Initialize(project=PROJECT)
    regions = [Region(n) for n in BOX]
    P.step1(regions)                                             # static layers, 100 m
    P.step2(regions)                                             # static layers, 1 km
    tasks = []
    for c in regions:                                            # training samples
        for k in P.RUN:
            a = c.samples_id(k, 7000)
            tasks.append(P.submit(ee.batch.Export.table.toAsset, a.split("/")[-1], asset_id=a,
                                  collection=P.sample_months(c, k, 7000)))
    P.wait(tasks)

    sites, tasks = pd.read_csv(ROOT / "eea_obs" / "region_sites.csv"), []
    for c in regions:
        tasks += export(c, sites)
        for year in (2025, 2019, 2022):
            P.TRAIN_YEAR = year                                  # year of the targets and monthly predictors
            tasks.append(P.submit(ee.batch.Export.table.toDrive,
                                  f"{c.name}_NO2_grid" + ("" if year == 2025 else str(year)),
                                  collection=X.grid_table(c, "NO2"), folder=DRIVE_FOLDER, fileFormat="CSV"))
        P.TRAIN_YEAR = 2025
    P.wait(tasks)


if __name__ == "__main__":
    main()
