"""
export_built_layer.py

Built-up fraction within 1 km (B in Equation 4) computed on the whole GHSL
layer. s5p_pipeline.py computes it tile by tile, so windows are cut at tile
edges; this script replaces those values at the ground sites and in the
windows of Figure 6.

Updates data/ground_test/sites.csv (built_1km; the tiled values are kept in
built_1km_tiled) and data/map_windows/<region>_2025.npz.

Usage: python scripts/export_built_layer.py      (Earth Engine, about 1 minute)
"""
import io
import urllib.request

import ee
import numpy as np
import pandas as pd
import rasterio

import ground_common as G
import s5p_pipeline as P
from config import PROJECT


def main():
    ee.Initialize(project=PROJECT)
    built = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020").select("built_surface").divide(1e4).unmask(0)
    img = P.focal_mean_native(built, 1000).rename("built_1km").toFloat()

    d = pd.read_csv(G.DATA / "sites.csv", dtype={"station_id": str})
    if "built_1km_tiled" not in d:
        d["built_1km_tiled"] = d.built_1km
    pts = d[["lon", "lat"]].drop_duplicates().reset_index(drop=True)
    got = {}
    for i in range(0, len(pts), 100):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"k": int(k)})
                                   for k, r in pts.iloc[i:i + 100].iterrows()])
        # the reducer names its output "first" for an image with one band
        res = img.reduceRegions(collection=fc, reducer=ee.Reducer.first(), crs=P.CRS,
                                crsTransform=[100, 0, 0, 0, -100, 0]).getInfo()
        got.update({f["properties"]["k"]: f["properties"]["first"] for f in res["features"]})
    pts["new"] = pts.index.map(got)
    new = d.merge(pts, on=["lon", "lat"], how="left").new
    change = (new - d.built_1km_tiled).abs() > 1e-9
    d["built_1km"] = d.built_1km_tiled.where(~change, new)
    d.to_csv(G.DATA / "sites.csv", index=False)
    print(change.sum(), "of", len(d), "rows differ from the tiled layer")

    for f in sorted((G.ROOT / "data" / "map_windows").glob("*.npz")):
        w = dict(np.load(f))
        h, n = w["no2"].shape
        url = img.getDownloadURL({"crs": P.CRS, "crs_transform": [100, 0, float(w["left"]), 0, -100, float(w["top"])],
                                  "dimensions": f"{n}x{h}", "format": "GEO_TIFF"})
        with rasterio.open(io.BytesIO(urllib.request.urlopen(url).read())) as s:
            w["built_1km"] = s.read(1).astype("float32")
        np.savez_compressed(f, **w)
        print(f.name)


if __name__ == "__main__":
    main()
