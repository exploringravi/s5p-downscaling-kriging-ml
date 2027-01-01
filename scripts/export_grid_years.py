"""Grid tables for the multi-year degradation test (NO2 and CO, 2019 and 2022).
Same content as export_tables.py grid, but with the targets, monthly predictors and the
year-dependent static layers (Sentinel-2 composite, annual LST) of each year.
Exports <City>_<KEY>_grid<YEAR> to Drive; download_drive.py fetches them.
Usage: python scripts/export_grid_years.py"""
import ee
import s5p_pipeline as P
import export_tables as X
from config import CITIES, DRIVE_FOLDER, PROJECT

YEARS = [2019, 2022]
KEYS = ["NO2", "CO"]

def main():
    ee.Initialize(project=PROJECT)
    cities = [P.City(n) for n in CITIES]
    tasks = []
    for yr in YEARS:
        P.TRAIN_YEAR = yr  # month_range, the Sentinel-2 composite and annual LST read this global
        for c in cities:
            for key in KEYS:
                tasks.append(P.submit(ee.batch.Export.table.toDrive, f"{c.name}_{key}_grid{yr}",
                                      collection=X.grid_table(c, key), folder=DRIVE_FOLDER,
                                      fileFormat="CSV"))
    P.log(f"export_grid_years: {len([t for t in tasks if t])} exports submitted or running")
    P.wait(tasks)
    P.log("export_grid_years done")

if __name__ == "__main__":
    main()
