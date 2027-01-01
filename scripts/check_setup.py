"""
check_setup.py
Run before the pipeline. Checks login, project, boundary assets, dataset access,
band names the pipeline relies on, and pipeline progress. Takes about a minute.
"""

import sys

import ee

from config import BOUNDARIES, CITIES, PROJECT, USER
from s5p_pipeline import ALBEDO_COEF, City, RUN, TARGETS

problems = []


def ok(msg):
    print(f"  OK    {msg}")


def bad(msg):
    print(f"  FAIL  {msg}")
    problems.append(msg)


def warn(msg):
    print(f"  WARN  {msg}")


def main():
    print("Earth Engine login and project")
    if PROJECT.startswith("your-"):
        bad("Set PROJECT in config.py")
        return
    try:
        ee.Initialize(project=PROJECT)
        ok(f"initialised with project {PROJECT}")
    except Exception as e:
        bad(f"initialise failed: {e}. Run the 'Authenticate Earth Engine' task.")
        return

    print("City boundaries")
    for city in CITIES:
        aid = USER + BOUNDARIES[city]
        try:
            kind = ee.data.getAsset(aid)["type"]
            n = ee.FeatureCollection(aid).size().getInfo()
            (ok if kind == "TABLE" and n > 0 else bad)(f"{aid}: {kind}, {n} feature(s)")
        except Exception as e:
            bad(f"{aid}: {e}")

    print("Datasets and band names")
    checks = {
        "GHSL built volume has built_volume_nres":
            lambda: "built_volume_nres" in ee.Image("JRC/GHSL/P2023A/GHS_BUILT_V/2020").bandNames().getInfo(),
        "GHSL building height has built_height":
            lambda: "built_height" in ee.Image("JRC/GHSL/P2023A/GHS_BUILT_H/2018").bandNames().getInfo(),
        "ETH canopy height readable":
            lambda: len(ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1").bandNames().getInfo()) > 0,
        "GRIP4 Europe has GP_RTP":
            lambda: "GP_RTP" in ee.FeatureCollection("projects/sat-io/open-datasets/GRIP4/Europe").first().propertyNames().getInfo(),
        "ERA5-Land monthly has needed bands":
            lambda: {"u_component_of_wind_10m", "temperature_2m", "dewpoint_temperature_2m",
                     "surface_solar_radiation_downwards_sum", "total_precipitation_sum"}
                    <= set(ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").first().bandNames().getInfo()),
    }
    for key in RUN:
        t = TARGETS[key]
        needed = [t["band"]] + (["cloud_fraction"] if t["cloud"] else [])
        checks[f"{key} collection has {', '.join(needed)}"] = (
            lambda t=t, needed=needed: set(needed) <= set(ee.ImageCollection(t["id"]).first().bandNames().getInfo()))
    for label, fn in checks.items():
        try:
            (ok if fn() else bad)(label)
        except Exception as e:
            bad(f"{label}: {e}")

    print(f"  INFO  albedo coefficients: {ALBEDO_COEF}")

    print("Pipeline progress")
    for city in CITIES:
        c = City(city)
        ids = c.static_a_tiles + c.static_b_tiles + c.static_c_tiles + [f"{USER}s5p_static1k_{city}"]
        for key in RUN:
            cs = TARGETS[key]["coarse"]
            ids += [f"{USER}s5p_samples_{city}_{key}_{cs}", f"{USER}s5p_samples_{city}_{key}_{cs * 3}"]
        have = 0
        for aid in ids:
            try:
                ee.data.getAsset(aid)
                have += 1
            except ee.EEException:
                pass
        print(f"  {city}: {have}/{len(ids)} intermediate assets exist")
    active = [t["description"] for t in ee.data.getTaskList() if t.get("state") in ("READY", "RUNNING")]
    print(f"  running or queued tasks: {active or 'none'}")


if __name__ == "__main__":
    main()
    if problems:
        print(f"\n{len(problems)} problem(s). Fix before running the pipeline.")
        sys.exit(1)
    print("\nReady.")