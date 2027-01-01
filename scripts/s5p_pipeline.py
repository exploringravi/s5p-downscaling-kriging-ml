"""
s5p_pipeline.py
One continuous run: Sentinel-5P (NO2, CO, SO2, O3) and MAIAC AOD (PM2.5 proxy)
downscaled to 100 m for Limassol, Perugia and Aachen. Earth Engine Python API.

Why Python and not one Code Editor script
  Earth Engine exports are asynchronous. The Code Editor cannot wait for one export
  to finish before starting the next. This script submits each step, waits for the
  tasks, then starts the next step. Nothing to click.

Steps (all cities in parallel)
  1  Static predictors at 100 m        -> 3 tile assets per city per band group
  2  1 km aggregate                    -> 1 asset per city
  3  Training sample tables            -> 10 table assets per city
  4  Train, validate, map              -> Drive folder S5P_downscaling
  Then download the folder and run s5p_outcome.py.

Step 1 is tiled
  The training domain (100 to 120 km across) is too big for Earth Engine to
  aggregate the 10 m land cover and road layers in one step: the farther the
  domain is from the equator, the more native pixels a single reprojection
  needs, and it hits Earth Engine's internal limit ("Reprojection output too
  large") well before the domain is fully covered. Step 1 splits each city's
  domain into TILE_SIZE squares, exports each tile as its own small asset,
  and static100() mosaics them back together for everything downstream. This
  means step 1 now submits on the order of 50 to 90 tasks per city instead
  of 3; each one is small and safe, but the step as a whole takes longer.

Resumable
  Finished assets are skipped. Tasks already running (also ones started from the
  Code Editor with the same name) are waited on, not duplicated. Stop and rerun anytime.

Setup (once)
  See README.md. Set PROJECT in config.py.

Run
  python scripts/s5p_pipeline.py                  all cities
  python scripts/s5p_pipeline.py Limassol Aachen  selected cities
"""

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import ee

# ============================================================== config
from config import BOUNDARIES, CITIES, DRIVE_FOLDER, PROJECT, USER

DOMAIN_RADIUS = {"Limassol": 120000, "Perugia": 100000, "Aachen": 100000}
TILE_SIZE = 50000  # metres; see "Step 1 is tiled" above
# Adjacent tile exports in step 1 used to abut exactly (tile i's x1 == tile i+1's x0), with
# no shared margin. Earth Engine renders each tile export's pixel grid independently, and a
# boundary that lands on a floating-point coordinate can be excluded from BOTH neighbours'
# grids, leaving a 1-pixel-wide strip of missing data along every tile seam in the mosaic.
# Since `land` (used as updateMask(land_fine) on every final downscaled band in step4) is
# built from this same mosaic, that seam propagated into every pollutant map as a thin line
# of masked pixels. Fix: export each tile with a small overlap margin so neighbours cover
# each other's edge; mosaic() then always has valid data for every pixel along the seam.
TILE_OVERLAP = 200  # metres (2 pixels at FINE=100m); small relative to TILE_SIZE, cheap to compute
# Bump this whenever step 1-3 asset identity needs to change (e.g. the tile-overlap fix
# above) so a rerun regenerates fresh assets instead of silently reusing old, stale ones
# that `submit()` would otherwise skip as already done.
VERSION = "v2"

TRAIN_YEAR = 2025
MAP_PERIODS = {
    "summer2025": ("2025-06-01", "2025-09-01"),
    "winter2025": ("2025-12-01", "2026-03-01"),
}
# Optional extra map years (config.CHANGE_YEARS). The RF is still
# trained on TRAIN_YEAR and the static predictors stay at TRAIN_YEAR, so between years only the
# coarse TROPOMI/MAIAC target and the ERA5-Land/MODIS dynamic predictors change. Exports keep the
# <City>_<period>_downscaled name; finished ones are skipped by the done log.
try:
    from config import CHANGE_YEARS
except ImportError:
    CHANGE_YEARS = []
_TODAY = datetime.now().strftime("%Y-%m-%d")
for _y in CHANGE_YEARS:
    if _y >= 2019 and f"{_y}-09-01" <= _TODAY:       # first full TROPOMI summer; complete seasons only
        MAP_PERIODS.setdefault(f"summer{_y}", (f"{_y}-06-01", f"{_y}-09-01"))
    if _y >= 2018 and f"{_y + 1}-03-01" <= _TODAY:
        MAP_PERIODS.setdefault(f"winter{_y}", (f"{_y}-12-01", f"{_y + 1}-03-01"))
RUN = ["NO2", "CO", "SO2", "O3", "AOD"]

CRS = "EPSG:3035"
FINE = 100
MID = 1000
CLOUD_MAX = 0.3
MIN_OBS = 5
LAND_MIN = 0.5
BLOCK = 30000
K = 5
MAX_SAMPLES_PER_MONTH = 3000
RF = dict(numberOfTrees=200, minLeafPopulation=5, bagFraction=0.7, seed=42)
POLL_SECONDS = 120
DONE_LOG = Path(__file__).resolve().parents[1] / "s5p_pipeline_done.json"

# Broadband albedo from Sentinel-2 surface reflectance: sum(coef * band) + c.
# Default: Liang (2001) shortwave coefficients (Landsat TM/ETM+), Sentinel-2 bands matched
# B2 (blue), B4 (red), B8 (NIR), B11 (SWIR1), B12 (SWIR2).
# Other coefficient sets can be used here. Any subset of B2, B3, B4, B8, B11, B12 is allowed.
ALBEDO_COEF = dict(B2=0.356, B4=0.130, B8=0.373, B11=0.085, B12=0.072, c=-0.0018)

DU = 1 / 4.4615e-4
TARGETS = {
    "NO2": dict(id="COPERNICUS/S5P/OFFL/L3_NO2", band="tropospheric_NO2_column_number_density",
                mult=1e6, unit="umol m-2", cloud=True, coarse=7000),
    "CO": dict(id="COPERNICUS/S5P/OFFL/L3_CO", band="CO_column_number_density",
               mult=1e3, unit="mmol m-2", cloud=False, coarse=7000),
    "SO2": dict(id="COPERNICUS/S5P/OFFL/L3_SO2", band="SO2_column_number_density",
                mult=DU, unit="DU", cloud=True, coarse=7000),
    # detrend=True: O3's total column is dominated by a near-constant stratospheric
    # background (around 300 DU), with only a small local urban-scale signal riding on
    # top. Training directly on absolute DU values forces the RF to spend most of its
    # capacity on the easy, large month-to-month background swings rather than the hard,
    # small spatial pattern -- which is exactly the part this pipeline needs. See
    # "detrend" handling in sample_months() and degradation_test() below: training
    # targets become domain-mean-subtracted anomalies, and downscale()'s existing
    # residual-correction step (which re-grounds the fine output to the true observed
    # coarse value regardless of what absolute level the RF itself predicts) needs no
    # change to keep producing correctly-scaled absolute output maps.
    "O3": dict(id="COPERNICUS/S5P/OFFL/L3_O3", band="O3_column_number_density",
               mult=DU, unit="DU", cloud=True, coarse=7000, detrend=True),
    "AOD": dict(id="MODIS/061/MCD19A2_GRANULES", band="Optical_Depth_055",
                mult=0.001, unit="-", cloud=False, coarse=1000),
}

GROUPS = {
    "emission": ["built_frac", "built_frac_1km", "built_vol_nres", "pop", "pop_2km", "ntl",
                 "road_share", "road_share_1km", "major_road_500m", "dist_major_road"],
    "surface": ["ndvi", "ndbi", "mndwi", "tree_frac", "tree_frac_1km", "crop_frac", "bare_frac",
                "bldg_height", "canopy_height", "albedo", "albedo_1km"],
    "terrain": ["elev", "slope", "tpi_5km", "dist_water"],
    "meteo": ["wind_speed", "wind_u", "wind_v", "t2m", "td2m", "ssrd", "precip"],
    "thermal": ["lst_day"],
}
USE = {
    "NO2": ["emission", "surface", "terrain", "meteo", "thermal"],
    "CO": ["emission", "surface", "terrain", "meteo", "thermal"],
    # SO2 had the narrowest predictor set of the five targets (no "surface" or "thermal"),
    # despite being the weakest target on every internal metric in the first full run.
    # Point sources (industrial plants, power stations) aren't directly represented by
    # anything in this feature set, but built-up structure (ndbi, bldg_height) and land
    # surface temperature (large industrial sites run hot) are the closest available
    # proxies, so give SO2 the same full predictor set as the other gas targets rather
    # than a narrower one with no specific justification.
    "SO2": ["emission", "surface", "terrain", "meteo", "thermal"],
    "O3": ["emission", "surface", "terrain", "meteo", "thermal"],
    "AOD": ["emission", "surface", "terrain", "meteo", "thermal"],
}
MONTHS = list(range(1, 13))


# ============================================================== task handling
def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}", flush=True)


def load_done():
    return set(json.loads(DONE_LOG.read_text())) if DONE_LOG.exists() else set()


def mark_done(desc):
    done = load_done()
    done.add(desc)
    DONE_LOG.write_text(json.dumps(sorted(done), indent=1))


def asset_exists(asset_id):
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException:
        return False


def active_task_id(description):
    for t in ee.data.getTaskList():
        if t.get("description") == description and t.get("state") in ("READY", "RUNNING"):
            return t["id"]
    return None


def submit(export_fn, description, asset_id=None, **kwargs):
    """Start an export unless its result exists or it is already running. Returns (desc, id) or None."""
    done = asset_exists(asset_id) if asset_id else description in load_done()
    if done:
        log(f"skip, done: {description}")
        return None
    tid = active_task_id(description)
    if tid:
        log(f"already running, waiting: {description}")
        return description, tid
    if asset_id:
        kwargs["assetId"] = asset_id
    task = export_fn(description=description, **kwargs)
    task.start()
    log(f"submitted: {description}")
    return description, task.id


def wait(tasks):
    pending = dict(t for t in tasks if t)
    failed = []
    while pending:
        for desc, tid in list(pending.items()):
            s = ee.data.getTaskStatus(tid)[0]
            state = s.get("state")
            if state in ("COMPLETED", "SUCCEEDED"):
                log(f"finished: {desc}")
                mark_done(desc)
                pending.pop(desc)
            elif state in ("FAILED", "CANCELLED", "CANCEL_REQUESTED"):
                log(f"FAILED: {desc}: {s.get('error_message', state)}")
                failed.append(desc)
                pending.pop(desc)
        if pending:
            time.sleep(POLL_SECONDS)
    if failed:
        raise RuntimeError(f"{len(failed)} task(s) failed: {failed}. Fix and rerun; finished work is kept.")


# ============================================================== helpers
def proj(s):
    return ee.Projection(CRS).atScale(s)


def names_for(key):
    return [n for g in USE[key] for n in GROUPS[g]]


def to100(img, max_px=512):
    # WorldCover is a 10 m grid in degrees: pixels shrink east-west with latitude.
    # 100 m needs about 141 inputs in Limassol, 160 in Perugia, 184 in Aachen.
    return img.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=max_px).reproject(proj(FINE))


def focal_mean(img, radius_m):
    # Boxcar needs a square kernel. Half-side r*sqrt(pi)/2 has the area of a circle of radius r.
    return img.reduceNeighborhood(
        reducer=ee.Reducer.mean(),
        kernel=ee.Kernel.square(radius=radius_m * math.sqrt(math.pi) / 2, units="meters"),
        optimization="boxcar",
    ).reproject(proj(FINE))


def focal_mean_native(img, radius_m):
    """Same as focal_mean, but leaves the image in its own native projection instead of
    snapping to FINE. Use this on a band whose native CRS is expensive for Earth Engine to
    reproject directly (GHSL's Mollweide grid, a degree-grid global mosaic): the neighborhood
    mean itself is still correct in meters, since EE converts a meters-radius kernel using
    the image's own nominal scale, and the one necessary reprojection is left for Export to
    do when it builds the final asset."""
    return img.reduceNeighborhood(
        reducer=ee.Reducer.mean(),
        kernel=ee.Kernel.square(radius=radius_m * math.sqrt(math.pi) / 2, units="meters"),
        optimization="boxcar",
    )


def coarsen(img, scale, max_px=512):
    return img.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=max_px).reproject(proj(scale))


def block_fold():
    c = ee.Image.pixelCoordinates(ee.Projection(CRS))
    return (c.select("x").divide(BLOCK).floor().multiply(7)
            .add(c.select("y").divide(BLOCK).floor().multiply(13))
            .mod(K).toInt().rename("fold"))


def tile_rects(xmin, xmax, ymin, ymax, size, crs, overlap=0):
    """Cover [xmin,xmax] x [ymin,ymax] (metres, in `crs`) with `size`-metre squares, each
    padded outward by `overlap` metres so neighbouring tiles share a strip along every
    internal edge (see TILE_OVERLAP above)."""
    nx = max(1, math.ceil((xmax - xmin) / size))
    ny = max(1, math.ceil((ymax - ymin) / size))
    rects = []
    for i in range(nx):
        for j in range(ny):
            x0, x1 = xmin + i * size, min(xmin + (i + 1) * size, xmax)
            y0, y1 = ymin + j * size, min(ymin + (j + 1) * size, ymax)
            rects.append(ee.Geometry.Rectangle(
                [x0 - overlap, y0 - overlap, x1 + overlap, y1 + overlap], proj=crs, geodesic=False))
    return rects


class City:
    def __init__(self, name):
        self.name = name
        self.fc = ee.FeatureCollection(USER + BOUNDARIES[name])
        self.region = self.fc.geometry().bounds(100)
        centre = self.fc.geometry().centroid(100)
        # Expressed in EPSG:3035 metres (not degrees) so the tile grid below is even.
        self.domain = centre.buffer(DOMAIN_RADIUS[name], 1000).bounds(1000).transform(CRS, 1)
        coords = self.domain.getInfo()["coordinates"][0]
        xs = [p[0] for p in coords]
        ys = [p[1] for p in coords]
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        self.tiles = tile_rects(xmin, xmax, ymin, ymax, TILE_SIZE, CRS, overlap=TILE_OVERLAP)

        def tile_ids(tag):
            return [f"{USER}s5p_static100{tag}_{VERSION}_{name}_t{i}" for i in range(len(self.tiles))]

        self.static_a_tiles = tile_ids("a")
        self.static_b_tiles = tile_ids("b")
        self.static_c_tiles = tile_ids("c")
        self.static_1k = f"{USER}s5p_static1k_{VERSION}_{name}"

    def samples_id(self, key, scale):
        return f"{USER}s5p_samples_{VERSION}_{self.name}_{key}_{scale}"

    def static100(self):
        # Each tile asset was exported with crs=CRS, scale=FINE, but mosaic() of several
        # separate assets does not expose one shared default projection to later callers,
        # so step 2's reduceResolution (in coarsen()) fails with "does not have a valid
        # default projection". The data really is on that single grid, so say so explicitly.
        a = ee.ImageCollection(self.static_a_tiles).mosaic().setDefaultProjection(proj(FINE))
        b = ee.ImageCollection(self.static_b_tiles).mosaic().setDefaultProjection(proj(FINE))
        d = ee.ImageCollection(self.static_c_tiles).mosaic().setDefaultProjection(proj(FINE))
        return a.addBands(b).addBands(d)

    def static_at(self, scale):
        if scale == FINE:
            return self.static100()
        if scale == MID:
            return ee.Image(self.static_1k)
        return coarsen(ee.Image(self.static_1k), scale, 512)

    def land_at(self, scale):
        return self.static_at(scale).select("land").gte(LAND_MIN)


def export_asset(city_desc, img, asset_id, scale, region):
    return submit(ee.batch.Export.image.toAsset, city_desc, asset_id=asset_id,
                  image=img.toFloat(), region=region, crs=CRS, scale=scale,
                  maxPixels=int(1e10), pyramidingPolicy={".default": "mean"}, shardSize=64)


# ============================================================== step 1: static 100 m
# Every function below takes `tile` (one TILE_SIZE square of a city's domain, see the
# City class) and clips or filters to it before any reduceResolution/reproject, so each
# call's native-resolution footprint stays small. A predictor with a focal_mean/distance
# kernel (up to 5 km radius) is computed slightly wrong within that radius of a tile edge,
# since it cannot see a few source pixels just across the boundary; this is a minor, local
# edge effect in a handful of predictor bands, traded off against the export simply working.
def s2_composite(c, tile):
    def mask_s2(im):
        scl = im.select("SCL")
        ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return im.select(["B2", "B3", "B4", "B8", "B11", "B12"]).updateMask(ok).divide(1e4)

    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(tile)
            .filterDate(f"{TRAIN_YEAR}-04-01", f"{TRAIN_YEAR}-10-01")
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
            .map(mask_s2).median().setDefaultProjection(proj(10)))


def albedo_image(c, tile):
    """Separate asset (static100c), so albedo can change without rebuilding static100a."""
    bands = [b for b in ALBEDO_COEF if b != "c"]
    alb = (s2_composite(c, tile).select(bands)
           .multiply(ee.Image.constant([ALBEDO_COEF[b] for b in bands]))
           .reduce(ee.Reducer.sum()).add(ALBEDO_COEF["c"])
           .reproject(proj(FINE)).unmask(0))
    return ee.Image.cat([alb.rename("albedo"), focal_mean(alb, 1000).rename("albedo_1km")])


def static_images(c, tile):
    # Clip every native-resolution source to this tile before any reduceResolution or
    # reproject. Earth Engine materializes the full footprint of a reprojected image, and
    # an unclipped mosaic or vector paint (effectively global) can blow past its internal
    # size limit ("Reprojection output too large") well before the real export region is
    # fully covered, which is what failed on the full, untiled domain.
    lc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(80).clip(tile)
    lc_frac = to100(ee.Image.cat([lc.eq(10), lc.eq(40), lc.eq(60), lc.eq(80)])
                    .rename(["tree", "crop", "bare", "water"]))

    # GHSL (Mollweide/ESRI:54009 native) and the two global degree-grid rasters (NTL, canopy
    # height) are the layers that actually failed, every time, in both a bare .reproject() and
    # a to100() reduceResolution+reproject, at an IDENTICAL pixel count regardless of tile size.
    # That means it isn't a region-size problem at all: reprojecting straight out of these
    # particular native grids is what Earth Engine can't do as a standalone step. So these are
    # left in their own native projection here, with no reduceResolution and no reproject, and
    # the single necessary reprojection is left for Export.image.toAsset to do internally when
    # it renders the final tile (crs=CRS, scale=FINE), which is a different, tiled code path
    # that both the "b" and "c" exports already came through successfully.
    built_s = (ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020").select("built_surface")
               .divide(1e4).clip(tile).unmask(0))
    built_v = (ee.Image("JRC/GHSL/P2023A/GHS_BUILT_V/2020").select("built_volume_nres")  # check band name
               .clip(tile).unmask(0))
    pop = (ee.Image("JRC/GHSL/P2023A/GHS_POP/2020").select("population_count")
           .clip(tile).unmask(0))
    ntl = (ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
           .filterDate("2024-01-01", "2025-01-01").select("avg_rad")
           .map(lambda im: im.resample("bilinear"))
           .median().setDefaultProjection(ee.Projection("EPSG:4326").atScale(463.8))
           .clip(tile).unmask(0))
    bldg_h = (ee.Image("JRC/GHSL/P2023A/GHS_BUILT_H/2018").select("built_height")
              .clip(tile).unmask(0))
    canopy_h = (ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1")
                .clip(tile).unmask(0))

    s2 = s2_composite(c, tile)
    spectral = ee.Image.cat([
        s2.normalizedDifference(["B8", "B4"]).rename("ndvi"),
        s2.normalizedDifference(["B11", "B8"]).rename("ndbi"),
        s2.normalizedDifference(["B3", "B11"]).rename("mndwi"),
    ])
    spectral = spectral.reproject(proj(FINE)).unmask(0)

    # Root cause (confirmed with diag_bands2.py): fastDistanceTransform throws
    # "Reprojection output too large" whenever its input came from a reduceResolution()
    # + reproject() pair, REGARDLESS of neighborhood radius -- even radius 5 fails on such
    # an input, while the same radius succeeds on a raw image or on one reached with a bare
    # .reproject(). lc_frac (built via to100(), i.e. reduceResolution+reproject) was exactly
    # that kind of input, so this band was broken independent of tiling, clipping, or any of
    # the GHSL/NTL/canopy fixes. Fix: build the water mask from `lc` directly (not lc_frac),
    # reach 500 m with a bare .reproject() (no reduceResolution), run the transform there
    # (60 pixels covers the same 30 km cap as before), then resample back up to FINE.
    water_500 = lc.eq(80).reproject(proj(500))
    dist_water = (water_500
                  .fastDistanceTransform(60, "pixels", "squared_euclidean")
                  .sqrt().multiply(500)
                  .resample("bilinear").reproject(proj(FINE))
                  .unmask(30000).min(30000))  # includes lakes

    a = ee.Image.cat([
        built_s.rename("built_frac"),
        # computed inside the tile, so windows are cut at its edge; see export_built_layer.py
        focal_mean_native(built_s, 1000).rename("built_frac_1km"),
        built_v.rename("built_vol_nres"),
        pop.rename("pop"),
        focal_mean_native(pop, 2000).rename("pop_2km"),
        ntl.rename("ntl"),
        spectral,
        lc_frac.select("tree").rename("tree_frac"),
        focal_mean(lc_frac.select("tree"), 1000).rename("tree_frac_1km"),
        lc_frac.select("crop").rename("crop_frac"),
        lc_frac.select("bare").rename("bare_frac"),
        bldg_h.rename("bldg_height"),
        canopy_h.rename("canopy_height"),
        dist_water.rename("dist_water"),
        ee.Image(1).subtract(lc_frac.select("water")).rename("land"),
    ])

    # Roads, GRIP4 (2018). GP_RTP: 1 highway, 2 primary, 3 secondary, 4 tertiary, 5 local.
    # ee.Image(0).paint(...) is a constant image painted with the vectors: everywhere the
    # vectors do not cover, it is still background 0 with no inherent bounds (effectively a
    # global image). Reprojecting that without clipping first is the likely original cause
    # of the "Reprojection output too large" failure.
    p_road = proj(50)
    roads = (ee.FeatureCollection("projects/sat-io/open-datasets/GRIP4/Europe")
             .merge(ee.FeatureCollection("projects/sat-io/open-datasets/GRIP4/Middle-East-Central-Asia"))
             .filterBounds(tile))
    major = roads.filter(ee.Filter.lte("GP_RTP", 3))
    road_all50 = ee.Image(0).byte().paint(roads, 1).clip(tile).reproject(p_road)
    road_maj50 = ee.Image(0).byte().paint(major, 1).clip(tile).reproject(p_road)
    road_all = to100(road_all50)
    road_maj = to100(road_maj50)
    dist_major = (road_maj50.fastDistanceTransform(200, "pixels", "squared_euclidean")
                  .sqrt().multiply(50).unmask(10000).min(10000)
                  .reduceResolution(reducer=ee.Reducer.min(), maxPixels=16).reproject(proj(FINE)))

    dem = (ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic()
           .setDefaultProjection(proj(30)).clip(tile).unmask(0))
    elev = to100(dem)

    b = ee.Image.cat([
        road_all.rename("road_share"),
        focal_mean(road_all, 1000).rename("road_share_1km"),
        focal_mean(road_maj, 500).rename("major_road_500m"),
        dist_major.rename("dist_major_road"),
        elev.rename("elev"),
        ee.Terrain.slope(elev).rename("slope"),
        elev.subtract(focal_mean(elev, 5000)).rename("tpi_5km"),
    ])
    return a, b


def step1(cities):
    tasks = []
    for c in cities:
        log(f"{c.name}: {len(c.tiles)} tile(s) of {TILE_SIZE / 1000:.0f} km")
        for i, tile in enumerate(c.tiles):
            a, b = static_images(c, tile)
            tasks.append(export_asset(f"s5p_static100a_{VERSION}_{c.name}_t{i}", a, c.static_a_tiles[i], FINE, tile))
            tasks.append(export_asset(f"s5p_static100b_{VERSION}_{c.name}_t{i}", b, c.static_b_tiles[i], FINE, tile))
            tasks.append(export_asset(f"s5p_static100c_{VERSION}_{c.name}_t{i}", albedo_image(c, tile),
                                      c.static_c_tiles[i], FINE, tile))
    wait(tasks)


# ============================================================== step 2: 1 km aggregate
def step2(cities):
    wait([export_asset(f"s5p_static1k_{VERSION}_{c.name}", coarsen(c.static100(), MID, 256),
                       c.static_1k, MID, c.domain) for c in cities])


# ============================================================== targets and dynamic predictors
def domain_mean(img, domain, scale, band="target"):
    """Mean of `band` over the whole city domain, as a server-side ee.Number. Used to
    detrend a target with a large, near-constant background (see TARGETS["O3"]["detrend"])."""
    return ee.Number(img.reduceRegion(reducer=ee.Reducer.mean(), geometry=domain, scale=scale,
                                      maxPixels=1e9, bestEffort=True).get(band))


def target_image(c, key, start, end):
    t = TARGETS[key]
    col = ee.ImageCollection(t["id"]).filterDate(start, end).filterBounds(c.domain)
    if t["cloud"]:
        col = col.map(lambda im: im.updateMask(im.select("cloud_fraction").lt(CLOUD_MAX)))
    col = col.select(t["band"])
    native = proj(1000) if key == "AOD" else ee.Projection("EPSG:4326").atScale(1113.2)
    return (col.mean().multiply(t["mult"])
            .updateMask(col.count().gte(MIN_OBS))
            .rename("target").setDefaultProjection(native))


def target_at(c, key, start, end, scale):
    mid = (target_image(c, key, start, end)
           .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64).reproject(proj(MID)))
    return mid if scale == MID else coarsen(mid, scale, 512)


def lst_annual():
    # Built on call, not at import: Earth Engine objects need ee.Initialize first
    return (ee.ImageCollection("MODIS/061/MOD11A2")
            .filterDate(f"{TRAIN_YEAR}-01-01", f"{TRAIN_YEAR + 1}-01-01")
            .select("LST_Day_1km").mean().multiply(0.02).subtract(273.15)
            .setDefaultProjection(proj(1000)))


def dynamic(start, end, scale):
    # ERA5-Land monthly means; sea gaps filled from neighbouring land cells.
    # Wind from monthly mean u/v is vector-mean wind.
    m = (ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(start, end).mean()
         .setDefaultProjection(ee.Projection("EPSG:4326").atScale(11132)))
    m = m.unmask(m.reduceNeighborhood(reducer=ee.Reducer.mean(),
                                      kernel=ee.Kernel.square(radius=3, units="pixels")))
    u = m.select("u_component_of_wind_10m")
    v = m.select("v_component_of_wind_10m")
    met = ee.Image.cat([
        u.hypot(v).rename("wind_speed"),
        u.rename("wind_u"),
        v.rename("wind_v"),
        m.select("temperature_2m").subtract(273.15).rename("t2m"),
        m.select("dewpoint_temperature_2m").subtract(273.15).rename("td2m"),
        m.select("surface_solar_radiation_downwards_sum").divide(1e6).rename("ssrd"),
        m.select("total_precipitation_sum").multiply(1000).rename("precip"),
    ]).resample("bilinear")
    lst = (ee.ImageCollection("MODIS/061/MOD11A2").filterDate(start, end)
           .select("LST_Day_1km").mean().multiply(0.02).subtract(273.15)
           .setDefaultProjection(proj(1000))
           .unmask(lst_annual()).rename("lst_day").resample("bilinear"))
    return met.addBands(lst).reproject(proj(scale)).toFloat()


def predictors(c, start, end, scale):
    return c.static_at(scale).addBands(dynamic(start, end, scale))


def month_range(m):
    start = ee.Date.fromYMD(TRAIN_YEAR, m, 1)
    return start, start.advance(1, "month")


def train(fc, names):
    return (ee.Classifier.smileRandomForest(**RF).setOutputMode("REGRESSION")
            .train(features=fc, classProperty="target", inputProperties=names))


# ============================================================== step 3: sample tables
def tag_month(fc, m):
    return fc.map(lambda f: f.set("month", m))


def sample_months(c, key, scale):
    names = names_for(key)
    land = c.land_at(scale)
    fold = block_fold()
    detrend = TARGETS[key].get("detrend", False)
    parts = []
    for m in MONTHS:
        start, end = month_range(m)
        tgt = target_at(c, key, start, end, scale)
        if detrend:
            tgt = tgt.subtract(ee.Image.constant(domain_mean(tgt, c.domain, scale))).rename("target")
        img = (predictors(c, start, end, scale).select(names)
               .addBands(tgt)
               .addBands(fold).updateMask(land))
        fc = img.sample(region=c.domain, projection=proj(scale), scale=scale,
                        numPixels=MAX_SAMPLES_PER_MONTH, seed=m, tileScale=16,
                        geometries=True, dropNulls=True)
        parts.append(tag_month(fc, m))
    return ee.FeatureCollection(parts).flatten()


def step3(cities):
    tasks = []
    for c in cities:
        for key in RUN:
            cs = TARGETS[key]["coarse"]
            for scale in (cs, cs * 3):
                aid = c.samples_id(key, scale)
                tasks.append(submit(ee.batch.Export.table.toAsset, aid.split("/")[-1],
                                    asset_id=aid, collection=sample_months(c, key, scale)))
    wait(tasks)


# ============================================================== step 4: train, validate, map
def metrics(fc, obs, pred, info):
    def add_err(f):
        e = ee.Number(f.get(pred)).subtract(ee.Number(f.get(obs)))
        return f.set({"e": e, "ae": e.abs(), "e2": e.pow(2)})

    d = fc.filter(ee.Filter.notNull([obs, pred])).map(add_err)
    mse = ee.Number(d.aggregate_mean("e2"))
    return ee.Feature(None, info).set({
        "n": d.size(),
        "bias": d.aggregate_mean("e"),
        "mae": d.aggregate_mean("ae"),
        "rmse": mse.sqrt(),
        "r": d.reduceColumns(ee.Reducer.pearsonsCorrelation(), [obs, pred]).get("correlation"),
        "skill_1_minus_mse_over_var": ee.Number(1).subtract(mse.divide(d.aggregate_total_var(obs))),
    })


def block_cv(fc, names):
    parts = []
    for k in range(K):
        rf = train(fc.filter(ee.Filter.neq("fold", k)), names)
        parts.append(fc.filter(ee.Filter.eq("fold", k)).classify(rf, "pred"))
    return ee.FeatureCollection(parts).flatten()


def degradation_test(c, key):
    t = TARGETS[key]
    names = names_for(key)
    cs = t["coarse"]
    ds = cs * 3
    detrend = t.get("detrend", False)
    rf_deg = train(ee.FeatureCollection(c.samples_id(key, ds))
                   .filter(ee.Filter.notNull(names + ["target"])), names)
    land = c.land_at(cs)

    parts = []
    for m in MONTHS:
        start, end = month_range(m)
        obs_c = target_at(c, key, start, end, cs)
        obs_d = coarsen(obs_c, ds, 64)
        rf_c = predictors(c, start, end, cs).select(names).classify(rf_deg).rename("rf")
        if detrend:
            # rf_deg was trained on anomalies relative to each month's own domain mean at
            # the ds scale (see sample_months). Re-ground rf_c to absolute units using that
            # same mean before comparing it against obs_d/bilinear, which stay absolute.
            mu = domain_mean(target_at(c, key, start, end, ds), c.domain, ds)
            rf_c = rf_c.add(ee.Image.constant(mu))
        resid = (obs_d.subtract(coarsen(rf_c.updateMask(land), ds, 64))
                 .resample("bilinear").reproject(proj(cs)))
        bil = obs_d.resample("bilinear").reproject(proj(cs)).rename("bilinear")
        img = ee.Image.cat([obs_c.rename("obs"), rf_c, rf_c.add(resid).rename("rf_resid"), bil]).updateMask(land)
        parts.append(img.sample(region=c.domain, projection=proj(cs), scale=cs,
                                numPixels=MAX_SAMPLES_PER_MONTH, seed=m, tileScale=16,
                                geometries=True, dropNulls=True))
    fc = ee.FeatureCollection(parts).flatten()

    def info(model):
        return {"target": key, "test": f"degradation_{ds}m_to_{cs}m", "model": model, "unit": t["unit"]}

    return [
        metrics(fc, "obs", "rf_resid", info("rf_residual")),
        metrics(fc, "obs", "rf", info("rf_raw")),
        metrics(fc, "obs", "bilinear", info("bilinear_baseline")),
    ]


def downscale(c, key, rf, start, end):
    cs = TARGETS[key]["coarse"]
    land_fine = c.land_at(FINE)
    rf_f = predictors(c, start, end, FINE).select(names_for(key)).classify(rf).updateMask(land_fine)
    obs_c = target_at(c, key, start, end, cs)
    rf_c = rf_f.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=256).reproject(proj(MID))
    if cs != MID:
        rf_c = coarsen(rf_c, cs, 512)
    resid = obs_c.subtract(rf_c).resample("bilinear").reproject(proj(FINE))
    return ee.Image.cat([
        rf_f.add(resid).rename(key),
        resid.rename(f"{key}_resid"),
        obs_c.reproject(proj(FINE)).rename(f"{key}_coarse"),
    ]).updateMask(land_fine)


def step4(cities):
    tasks = []
    for c in cities:
        metric_list, importance = [], []
        outputs = {p: [] for p in MAP_PERIODS}
        for key in RUN:
            t = TARGETS[key]
            names = names_for(key)
            # .sample(dropNulls=True) drops a feature when a selected band is present but
            # null -- it does NOT catch a feature where the band is entirely absent (a fully
            # masked pixel, most often one landing on a seam between mosaicked static100
            # tiles), which is what "Property '...' is missing" means. Filter those out before
            # training/classifying, which require every listed property on every feature.
            fc = (ee.FeatureCollection(c.samples_id(key, t["coarse"]))
                  .filter(ee.Filter.notNull(names + ["target"])))
            rf = train(fc, names)
            metric_list.append(metrics(block_cv(fc, names), "target", "pred",
                                       {"target": key, "test": f"block_cv_{t['coarse']}m",
                                        "model": "rf", "unit": t["unit"]}))
            metric_list += degradation_test(c, key)
            importance.append(ee.Feature(None, ee.Dictionary(rf.explain().get("importance"))).set("target", key))
            for p, (start, end) in MAP_PERIODS.items():
                outputs[p].append(downscale(c, key, rf, start, end))

        tasks.append(submit(ee.batch.Export.table.toDrive, f"{c.name}_metrics",
                            collection=ee.FeatureCollection(metric_list),
                            folder=DRIVE_FOLDER, fileFormat="CSV"))
        tasks.append(submit(ee.batch.Export.table.toDrive, f"{c.name}_importance",
                            collection=ee.FeatureCollection(importance),
                            folder=DRIVE_FOLDER, fileFormat="CSV"))
        for p in MAP_PERIODS:
            tasks.append(submit(ee.batch.Export.image.toDrive, f"{c.name}_{p}_downscaled",
                                image=ee.Image.cat(outputs[p]).clipToCollection(c.fc).toFloat().unmask(-9999),
                                folder=DRIVE_FOLDER, region=c.region, crs=CRS, scale=FINE,
                                maxPixels=int(1e10)))
    wait(tasks)


# ============================================================== main
def main():
    names = sys.argv[1:] or CITIES
    unknown = set(names) - set(CITIES)
    if unknown:
        sys.exit(f"Unknown city: {sorted(unknown)}. Options: {CITIES}")
    if PROJECT.startswith("your-"):
        sys.exit("Set PROJECT in config.py, then run check_setup.py.")
    ee.Initialize(project=PROJECT)
    cities = [City(n) for n in names]

    for label, step in [("1 static 100 m", step1), ("2 aggregate 1 km", step2),
                        ("3 sample tables", step3), ("4 train, validate, map", step4)]:
        log(f"=== step {label} ===")
        step(cities)

    log(f"All done. Download Drive folder '{DRIVE_FOLDER}' and run s5p_outcome.py.")


if __name__ == "__main__":
    main()