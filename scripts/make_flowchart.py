"""
make_flowchart.py

Methodology framework figure. Data boxes white, method steps grey and
numbered, machine-learning models as peach parallelograms, results as teal
numbered boxes. White inner boxes list the extension tests.
Thumbnails come from the real summer 2025 maps: Aachen NO2 for the\ndownscaling sequence, all three cities for the hotspot index.

Usage: python scripts/make_flowchart.py [project_root]
Writes results/figures/fig_methods_framework.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
import numpy as np
import rasterio

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = ROOT / "results" / "figures" / "fig_methods_framework.png"
INK, INK2 = "#0b0b0b", "#52514e"
GREY, PEACH, TEAL = "#e6e6e3", "#f8cba3", "#5fa89a"
SEQ = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SEQ.set_bad("white")
DIV = LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f2f2f0", "#e34948"])
DIV.set_bad("white")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman"], "mathtext.fontset": "stix"})
W, H = 150, 100

fig = plt.figure(figsize=(7.2, 7.2 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def box(x0, y0, x1, y1, fc="white", dashed=False, lw=0.9, ec=INK, r=0.6):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=(0, (3, 2)) if dashed else "-", zorder=2))


def text(x, y, s, size=6.6, bold=False, ha="center", va="center", color=INK, italic=False):
    ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va=va, color=color,
            style="italic" if italic else "normal", zorder=5, linespacing=1.25)


def arrow(x0, y0, x1, y1, color=INK, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))


def line(xs, ys, color=INK, ls="-"):
    ax.plot(xs, ys, color=color, lw=0.9, ls=ls, zorder=3)


def para(x0, y0, x1, y1, label, dashed=False):
    s = 1.6
    ax.add_patch(Polygon([(x0 + s, y0), (x1, y0), (x1 - s, y1), (x0, y1)], closed=True, fc=PEACH, ec=INK,
                         lw=0.9, ls=(0, (3, 2)) if dashed else "-", zorder=3))
    text((x0 + x1) / 2, (y0 + y1) / 2, label, size=6.4)


def step(x0, y0, x1, y1, title, lines, planned=None, planned_h=0):
    box(x0, y0, x1, y1, fc=GREY)
    text((x0 + x1) / 2, y0 + 2.4, title, size=7, bold=True)
    y = y0 + 5.4
    for s in lines:
        text((x0 + x1) / 2, y + (1.3 if "\n" in s else 0), s, size=6.2)
        y += 3.4 if "\n" not in s else 6.0
    if planned:
        py0 = y1 - planned_h - 1
        box(x0 + 1, py0, x1 - 1, y1 - 1, fc="white", lw=0.8)
        text((x0 + x1) / 2, py0 + 2.2, "Extension tests", size=6, bold=True, color=INK2)
        text((x0 + x1) / 2, py0 + 2.2 + (planned_h - 2.2) / 2 + 0.6, planned, size=5.9, color=INK2)


def thumb(arr, x0, y0, w, cmap, vmin, vmax, caption):
    h, ww = arr.shape
    n = max(h, ww)
    pad = np.full((n, n), np.nan)
    pad[(n - h) // 2:(n - h) // 2 + h, (n - ww) // 2:(n - ww) // 2 + ww] = arr
    ax.imshow(pad, extent=(x0, x0 + w, y0 + w, y0), cmap=cmap, vmin=vmin, vmax=vmax, zorder=3,
              interpolation="nearest")
    ax.add_patch(plt.Rectangle((x0, y0), w, w, fill=False, ec=INK2, lw=0.6, zorder=4))
    text(x0 + w / 2, y0 + w + 1.6, caption, size=5.8, italic=True, color=INK2)


def band(f, n):
    with rasterio.open(f) as s:
        a = s.read(list(s.descriptions).index(n) + 1).astype(float)
    a[a == -9999] = np.nan
    return a



def crop(a):
    r = np.where(np.isfinite(a).any(1))[0]; c = np.where(np.isfinite(a).any(0))[0]
    return a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


# ---------------- row A: data ----------------
box(2, 2, 34, 15)
text(18, 5.0, "Sentinel-5P TROPOMI", size=6.6, bold=True)
text(18, 8.6, "Level 3 offline, 2025", size=5.9)
text(18, 11.9, "NO₂, CO, SO₂, O₃ columns, 7 km", size=5.9)
box(37, 2, 63, 15)
text(50, 5.0, "MODIS MAIAC", size=6.6, bold=True)
text(50, 8.6, "MCD19A2, 2025", size=5.9)
text(50, 11.9, "AOD at 550 nm, 1 km", size=5.9)
box(66, 2, 148, 15)
text(107, 4.7, "Predictors at 100 m (33)", size=6.6, bold=True)
text(68, 8.4, "Emission proxies (10): GHSL, VIIRS, GRIP4 roads", size=5.5, ha="left")
text(68, 11.6, "Surface cover (11): Sentinel-2, WorldCover, canopy", size=5.5, ha="left")
text(108, 8.4, "Terrain (4): GLO-30 DEM", size=5.5, ha="left")
text(108, 11.6, "Meteorology (7): ERA5-Land, monthly", size=5.5, ha="left")
text(129, 8.4, "LST (1): MODIS, monthly", size=5.5, ha="left")

# ---------------- row B: steps 1 to 4 ----------------
yb0, yb1 = 20, 47
line([18, 18], [15, 17.5]); line([50, 50], [15, 17.5]); line([18, 50], [17.5, 17.5]); arrow(18, 17.5, 18, yb0)
step(2, yb0, 34, yb1, "1) Preprocessing",
     ["Cloud fraction < 0.3", "5 or more retrievals\nper month", "7 km grid (AOD 1 km),\nEPSG:3035"])
arrow(34, 33.5, 37, 33.5)
step(37, yb0, 63, yb1, "2) Sampling",
     ["Land cells, up to 3000\nper month", "12 months of 2025", "Predictors on the\nsame grid"])
arrow(63, 33.5, 66, 33.5)
arrow(85, 15, 85, yb0)
box(66, yb0, 104, yb1, fc=GREY)
text(85, yb0 + 2.6, "3) Model training", size=6.8, bold=True)
para(68.5, yb0 + 5.2, 101.5, yb0 + 10.2, "Random Forest: 200 trees, leaf 5")
para(68.5, yb0 + 11.8, 84.2, yb0 + 16.8, "XGBoost")
para(85.8, yb0 + 11.8, 101.5, yb0 + 16.8, "Linear")
text(85, yb0 + 19.8, "Per city and pollutant", size=5.7, color=INK2)
text(85, yb0 + 23.2, "O₃ on monthly anomaly", size=5.7, color=INK2)
arrow(104, 33.5, 107, 33.5)
box(107, yb0, 148, yb1, fc=GREY)
text(127.5, yb0 + 2.6, "4) Downscaling to 100 m", size=6.8, bold=True)
text(127.5, yb0 + 6.0, "f(X₁₀₀) + bilinear[ y_c − mean f in cell ]".replace("−", "minus"), size=5.6)
for i, c in enumerate(["Limassol", "Perugia", "Aachen"]):
    a = crop(band(ROOT / "S5P_downscaling" / f"{c}_summer2025_downscaled.tif", "NO2"))
    lo_, hi_ = np.nanpercentile(a, [2, 98])
    thumb(a, 109.5 + i * 12.6, yb0 + 8.6, 11.0, SEQ, lo_, hi_, c)
text(127.5, yb0 + 25.4, "NO₂ at 100 m, summer 2025", size=5.5, italic=True, color=INK2)

# ---------------- row C: steps 5 to 8 ----------------
cols = [(2, 37), (39, 74), (76, 111), (113, 148)]
yc0, yc1 = 54, 82
line([127.5, 127.5], [yb1, 50.5]); line([19.5, 130.5], [50.5, 50.5])
for a_, b_ in cols:
    arrow((a_ + b_) / 2, 50.5, (a_ + b_) / 2, yc0)
step(cols[0][0], yc0, cols[0][1], yc1, "5) Predictive skill",
     ["Blocked CV: 30 km, 5 folds", "Degradation test, factors 2 to 4"],
     planned="Bilinear and kriging (ATPK);\nRF, XGBoost, linear, ATPRK;\nbootstrap 95% CI", planned_h=11)
step(cols[1][0], yc0, cols[1][1], yc1, "6) Texture diagnostics",
     ["Within-cell variance share", "Season and pollutant r"],
     planned="Predictor ablation\n(static, dynamic);\n2019 and 2022 maps", planned_h=11)
step(cols[2][0], yc0, cols[2][1], yc1, "7) Station check",
     ["EEA E2a stations, 2025", "Unit-free r and ρ, 100 m vs native"],
     planned="Full training\ndomains;\npaired bootstrap of ρ", planned_h=11)
step(cols[3][0], yc0, cols[3][1], yc1, "8) Relative hotspot index",
     ["NO₂, CO, AOD; pooled percentiles", "Resolution and weighting tests"],
     planned="Native vs 100 m\nhotspot overlap\n(Jaccard)", planned_h=11)

# ---------------- row D: results ----------------
res_txt = ["Learners vs\ngeostatistics", "Origin of sub-pixel\ntexture",
           "Ground support for\n100 m detail", "Effect on hotspot\nlocation"]
for i, ((a_, b_), t) in enumerate(zip(cols, res_txt)):
    arrow((a_ + b_) / 2, yc1, (a_ + b_) / 2, 85)
    box(a_ + 1, 85, b_, 92, fc=TEAL, lw=1.0, r=0.3)
    text((a_ + b_) / 2 + 1.5, 88.5, t, size=6.2, color="white", bold=True)
    ax.add_patch(Circle((a_ + 1.6, 85.6), 1.7, fc="white", ec=INK, lw=0.9, zorder=6))
    ax.text(a_ + 1.6, 85.65, str(i + 1), fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=7)

# ---------------- question and legend ----------------
text(48, 96.5, "Which parts of a 100 m downscaled satellite air-quality map does the evidence support?",
     size=6.4, bold=True, italic=True)
lx = 103
box(lx, 94.8, lx + 4, 98.2); text(lx + 5, 96.5, "Data", size=5.8, ha="left")
lx = 113
box(lx, 94.8, lx + 4, 98.2, fc=GREY); text(lx + 5, 96.5, "Method", size=5.8, ha="left")
lx = 125
ax.add_patch(Polygon([(lx + 1, 94.8), (lx + 4, 94.8), (lx + 3, 98.2), (lx, 98.2)], fc=PEACH, ec=INK, lw=0.9, zorder=3))
text(lx + 5, 96.5, "Model", size=5.8, ha="left")
lx = 136
box(lx, 94.8, lx + 4, 98.2, fc=TEAL, r=0.3); text(lx + 5, 96.5, "Result", size=5.8, ha="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300, facecolor="white")
