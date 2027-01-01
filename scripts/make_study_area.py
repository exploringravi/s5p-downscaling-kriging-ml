"""
make_study_area.py

Figure 1: study areas. Overview of the three cities and the two test regions, then one panel per
city with the training domain, the mapped city area, the 7 km TROPOMI grid
over the city and the EEA stations used (data/used_sites.csv).

Needs Natural Earth 10m coastline and countries GeoJSON in ne/ (from
github.com/nvkelso/natural-earth-vector, geojson folder).
Usage: python scripts/make_study_area.py [project_root] [natural_earth_dir]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
NE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "ne"
OUT = ROOT / "results" / "figures" / "fig1_study_area.png"
CITIES = ["Limassol", "Perugia", "Aachen"]
RADIUS = {"Limassol": 120000, "Perugia": 100000, "Aachen": 100000}
COARSE = 7000
INK, INK2, LAND, SEA = "#0b0b0b", "#52514e", "#f3f2ee", "#e3eef9"
CITY_COL = "#2a78d6"
ST_COL = {"traffic": "#eb6834", "background": "#1baf7a", "industrial": "#6250d6"}
TO = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)

plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white",
                     "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman"], "mathtext.fontset": "stix", "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def lines(path):
    out = []
    for f in json.load(open(path))["features"]:
        g = f["geometry"]
        if g is None:
            continue
        parts = {"LineString": [g["coordinates"]], "MultiLineString": g["coordinates"],
                 "Polygon": g["coordinates"], "MultiPolygon": [r for p in g["coordinates"] for r in p]}[g["type"]]
        for p in parts:
            a = np.asarray(p)
            if a.ndim == 2 and len(a) > 1:
                out.append(a)
    return out


def draw(ax, segs, box, **kw):
    x0, x1, y0, y1 = box
    for a in segs:
        x, y = TO.transform(a[:, 0], a[:, 1])
        x, y = np.asarray(x), np.asarray(y)
        if x.max() < x0 or x.min() > x1 or y.max() < y0 or y.min() > y1:
            continue
        ax.plot(x, y, **kw)


def polys(path):
    out = []
    for f in json.load(open(path))["features"]:
        g = f["geometry"]
        if g is None:
            continue
        rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [p[0] for p in g["coordinates"]]
        out += [np.asarray(r) for r in rings if len(r) > 3]
    return out


def fill(ax, rings, box):
    x0, x1, y0, y1 = box
    for a in rings:
        x, y = TO.transform(a[:, 0], a[:, 1])
        x, y = np.asarray(x), np.asarray(y)
        if x.max() < x0 or x.min() > x1 or y.max() < y0 or y.min() > y1:
            continue
        ax.fill(x, y, color=LAND, lw=0, zorder=0.5)


def city_mask(city):
    with rasterio.open(ROOT / "S5P_downscaling" / f"{city}_summer2025_downscaled.tif") as s:
        a = s.read(list(s.descriptions).index("NO2") + 1)
        b = s.bounds
    m = (a != -9999).astype(float)
    m[m == 0] = np.nan
    return m, (b.left, b.right, b.bottom, b.top)


def main():
    coast = lines(NE / "ne_10m_coastline.geojson")
    borders = lines(NE / "ne_10m_admin_0_countries.geojson")
    land = polys(NE / "ne_10m_admin_0_countries.geojson")
    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
    ov = fig.add_subplot(gs[0, :])
    box = (2.3e6, 6.6e6, 1.4e6, 3.6e6)
    ov.set_facecolor(SEA)
    fill(ov, land, box)
    draw(ov, borders, box, color=INK2, lw=0.3)
    draw(ov, coast, box, color=INK2, lw=0.5)
    ov.set_xlim(box[0], box[1]); ov.set_ylim(box[2], box[3]); ov.set_aspect("equal")
    ov.set_xticks([]); ov.set_yticks([])
    ov.set_title("(a) Study cities, ETRS89-LAEA (EPSG:3035)")
    centres = {}
    for c in CITIES:
        m, ext = city_mask(c)
        yy, xx = np.nonzero(np.isfinite(m))
        cx = ext[0] + (xx.mean() + 0.5) * 100
        cy = ext[3] - (yy.mean() + 0.5) * 100
        centres[c] = (cx, cy)
        r = RADIUS[c]
        ov.add_patch(plt.Rectangle((cx - r, cy - r), 2 * r, 2 * r, fill=False, ec=CITY_COL, lw=1))
        ov.plot(cx, cy, "o", color=CITY_COL, ms=4)
        left = c == "Limassol"
        ov.text(cx - r - 30000 if left else cx + r + 30000, cy, c, va="center",
                ha="right" if left else "left", fontsize=10, color=INK,
                bbox=dict(fc="white", ec="none", pad=1))

    for nm, (x0, x1, y0, y1), ha in (("Luxembourg", (4018000, 4221000, 2772000, 2975000), "left"), ("Flanders", (3738000, 3941000, 3038000, 3241000), "right")):
        ov.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#c0392b", lw=1, ls=(0, (3, 1.5))))
        ov.text(x1 + 30000 if ha == "left" else x0 - 30000, (y0 + y1) / 2, nm, va="center", ha=ha, fontsize=10, color=INK, bbox=dict(fc="white", ec="none", pad=1))
    for i, c in enumerate(CITIES):
        ax = fig.add_subplot(gs[1, i])
        cx, cy = centres[c]
        r = RADIUS[c]
        b = (cx - r, cx + r, cy - r, cy + r)
        ax.set_facecolor(SEA)
        fill(ax, land, b)
        draw(ax, borders, b, color=INK2, lw=0.4)
        draw(ax, coast, b, color=INK2, lw=0.6)
        m, ext = city_mask(c)
        ax.imshow(m, extent=(ext[0], ext[1], ext[2], ext[3]), cmap=matplotlib.colors.ListedColormap([CITY_COL]),
                  alpha=0.85, zorder=3, interpolation="nearest")
        gx = np.arange(np.floor(ext[0] / COARSE) * COARSE, ext[1] + COARSE, COARSE)
        gy = np.arange(np.floor(ext[2] / COARSE) * COARSE, ext[3] + COARSE, COARSE)
        for x in gx:
            ax.plot([x, x], [gy[0], gy[-1]], color=INK2, lw=0.3, zorder=4)
        for y in gy:
            ax.plot([gx[0], gx[-1]], [y, y], color=INK2, lw=0.3, zorder=4)
        o = pd.read_csv(ROOT / "data" / "used_sites.csv"); o = o[o.city == c]
        sx, sy = TO.transform(o.lon.to_numpy(), o.lat.to_numpy())
        for t, col in ST_COL.items():
            k = (o.station_type == t).to_numpy()
            ax.scatter(np.asarray(sx)[k], np.asarray(sy)[k], s=(8 if c=="Aachen" else 14), color=col, edgecolor="white", lw=0.4, zorder=5)
        ax.set_xlim(b[0], b[1]); ax.set_ylim(b[2], b[3]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"({'bcd'[i]}) {c}, {2 * r // 1000:.0f} km domain")
        ax.plot([b[0] + 0.06 * 2 * r, b[0] + 0.06 * 2 * r + 50000], [b[2] + 0.06 * 2 * r] * 2, color=INK, lw=1.5, zorder=6)
        ax.text(b[0] + 0.06 * 2 * r + 25000, b[2] + 0.08 * 2 * r, "50 km", ha="center", fontsize=9, zorder=6)
    handles = [Line2D([], [], marker="s", ls="", color=CITY_COL, label="Mapped city area (100 m)"),
               Line2D([], [], color=INK2, lw=0.6, label="7 km TROPOMI grid over city"),
               Line2D([], [], color="#c0392b", lw=1, ls=(0, (3, 1.5)), label="Test region, NO$_2$ sites only")] + \
              [Line2D([], [], marker="o", ls="", color=col, label=f"EEA site, {t}") for t, col in ST_COL.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)


if __name__ == "__main__":
    main()
