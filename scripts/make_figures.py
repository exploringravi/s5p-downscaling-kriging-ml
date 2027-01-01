"""
make_figures.py

Figures and tables for the manuscript, from the v2 pipeline outputs and the
v3 analysis. Run after build_hotspot_index.py.

Usage
  python scripts/make_figures.py [project_root]
Writes results/figures/*.png and results/tables/*.csv
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
DS = ROOT / "S5P_downscaling"
HI = ROOT / "results" / "hotspot_index"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
CITIES = ["Limassol", "Perugia", "Aachen"]
PERIODS = ["summer2025", "winter2025"]
PLABEL = {"summer2025": "Summer 2025 (JJA)", "winter2025": "Winter 2025/26 (DJF)"}
TARGETS = ["NO2", "CO", "SO2", "O3", "AOD"]
TLABEL = {"NO2": "NO$_2$", "CO": "CO", "SO2": "SO$_2$", "O3": "O$_3$", "AOD": "AOD"}
CITY_COL = {"Limassol": "#2a78d6", "Perugia": "#eb6834", "Aachen": "#1baf7a"}
GROUP_COL = {"meteorology": "#2a78d6", "land surface temperature": "#eb6834",
             "terrain": "#1baf7a", "surface cover": "#eda100", "emission proxies": "#e87ba4"}
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SEQ.set_bad("white")
MAPC = LinearSegmentedColormap.from_list("map", ["#fff8d6", "#fed976", "#fd8d3c", "#e5482f", "#b10026", "#5c0016"])
MAPC.set_bad("white")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GROUPS = {
    "emission proxies": ["built_frac", "built_frac_1km", "built_vol_nres", "pop", "pop_2km", "ntl",
                         "road_share", "road_share_1km", "major_road_500m", "dist_major_road"],
    "surface cover": ["ndvi", "ndbi", "mndwi", "tree_frac", "tree_frac_1km", "crop_frac", "bare_frac",
                      "bldg_height", "canopy_height", "albedo", "albedo_1km"],
    "terrain": ["elev", "slope", "tpi_5km", "dist_water"],
    "meteorology": ["wind_speed", "wind_u", "wind_v", "t2m", "td2m", "ssrd", "precip"],
    "land surface temperature": ["lst_day"],
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman"], "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def band(path, name):
    with rasterio.open(path) as s:
        a = s.read(list(s.descriptions).index(name) + 1).astype("float64")
    a[a == -9999] = np.nan
    return a


def fig_skill():
    v = pd.read_csv(ROOT / "S5P_outcome" / "verdict.csv")
    v["rmse_diff_pct"] = -v["gain_vs_bilinear_pct"]
    v.to_csv(TAB / "tableA1_cv_degradation.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    x = np.arange(len(TARGETS))
    w = 0.26
    for ax, col, title, ylab in [(axes[0], "cv_skill", "(a) Blocked cross-validation", "Skill (1 - MSE/variance)"),
                                 (axes[1], "rmse_diff_pct", "(b) Degradation test", "RMSE difference vs bilinear (%)")]:
        for i, c in enumerate(CITIES):
            d = v[v.city == c].set_index("target").loc[TARGETS]
            ax.bar(x + (i - 1) * w, d[col], w * 0.9, color=CITY_COL[c], label=c, zorder=3)
        ax.set_xticks(x, [TLABEL[t] for t in TARGETS])
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.axhline(0, color=INK2, lw=0.8, zorder=4)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    axes[0].set_ylim(0, 1)
    axes[1].axhspan(-2, 2, color="#f0efec", zorder=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=8)
    fig.savefig(FIG / "fig2_cv_vs_degradation.png", dpi=300)
    plt.close(fig)


def fig_importance():
    rows = []
    for c in CITIES:
        imp = pd.read_csv(DS / f"{c}_importance.csv")
        for _, r in imp.iterrows():
            tot = sum(r[f] for g in GROUPS.values() for f in g if f in r and pd.notna(r[f]))
            row = {"city": c, "target": r["target"]}
            for g, fs in GROUPS.items():
                row[g] = sum(r[f] for f in fs if f in r and pd.notna(r[f])) / tot
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table_importance_by_group.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, constrained_layout=True)
    order = ["meteorology", "land surface temperature", "terrain", "surface cover", "emission proxies"]
    for ax, c in zip(axes, CITIES):
        d = df[df.city == c].set_index("target").loc[TARGETS]
        bottom = np.zeros(len(TARGETS))
        for g in order:
            ax.bar(np.arange(len(TARGETS)), d[g], 0.7, bottom=bottom, color=GROUP_COL[g],
                   label=g, edgecolor="white", linewidth=1, zorder=3)
            bottom += d[g].to_numpy()
        ax.set_xticks(np.arange(len(TARGETS)), [TLABEL[t] for t in TARGETS])
        ax.set_title(c)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share of total importance")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, fontsize=7.5)
    fig.savefig(FIG / "fig3_importance_groups.png", dpi=300)
    plt.close(fig)
    return df


def variance_table():
    rows = []
    for c in CITIES:
        for p in PERIODS:
            f = DS / f"{c}_{p}_downscaled.tif"
            for t in TARGETS:
                a, b = band(f, t), band(f, f"{t}_coarse")
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() < 10:
                    continue
                # direct decomposition: within-cell sum of squares over total sum of squares
                x = pd.Series(a[m]); cell = np.round(b[m], 8)
                within = ((x - x.groupby(cell).transform("mean")) ** 2).sum() / ((x - x.mean()) ** 2).sum()
                rows.append(dict(city=c, period=p, target=t,
                                 native_cells_in_boundary=int(np.unique(cell).size),
                                 pixels_100m=int(m.sum()),
                                 share_var_within_native=within))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table_within_cell_variance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 2.8), constrained_layout=True)
    x = np.arange(len(TARGETS))
    w = 0.26
    for i, c in enumerate(CITIES):
        d = df[df.city == c].groupby("target").share_var_within_native.agg(["mean", "min", "max"]).reindex(TARGETS)
        ax.bar(x + (i - 1) * w, d["mean"], w * 0.9, color=CITY_COL[c], label=c, zorder=3)
        ax.errorbar(x + (i - 1) * w, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]],
                    fmt="none", ecolor=INK2, lw=0.8, capsize=2, zorder=4)
    ax.set_xticks(x, [TLABEL[t] for t in TARGETS])
    ax.set_ylabel("Share of 100 m variance\nwithin native cells")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    fig.savefig(FIG / "fig4_within_cell_variance.png", dpi=300)
    plt.close(fig)
    return df


HOTLINE = "#00a8e8"   # outline of the top 10% of pixels


def pad_square(a):
    h, w = a.shape
    n = int(max(h, w) * 1.08)
    out = np.full((n, n), np.nan)
    y0, x0 = (n - h) // 2, (n - w) // 2
    out[y0:y0 + h, x0:x0 + w] = a
    return out


def scale_bar(ax, n_px, km):
    L = km * 1000 / 100
    x1 = n_px * 0.97
    ax.plot([x1 - L, x1], [n_px * 0.97] * 2, color=INK, lw=1.5)
    ax.text(x1 - L / 2, n_px * 0.95, f"{km} km", ha="center", va="bottom", fontsize=7, color=INK)


def mapbar(ax, a, km):
    """Scale bar in the bottom corner (left or right) that holds fewer map pixels."""
    h, w = a.shape; L = km * 10; m = 3
    box = slice(int(h * 0.82), h)
    left = np.isfinite(a[box, :L + 2 * m]).sum() < np.isfinite(a[box, w - L - 2 * m:]).sum()
    x0 = m if left else w - L - m
    ax.plot([x0, x0 + L], [h - m] * 2, color="black", lw=1.6, solid_capstyle="butt")
    ax.text(x0 + L / 2, h - m - 3, f"{km} km", ha="center", va="bottom", fontsize=9)


def fig_index_maps():
    maps = {(c, p): crop(band(HI / f"{c}_{p}_hotspot.tif", "hotspot_index_0to1")) for c in CITIES for p in PERIODS}
    vals = np.concatenate([m[np.isfinite(m)] for m in maps.values()])
    vmin, vmax = np.percentile(vals, [2, 98])
    ratios = [maps[(c, PERIODS[0])].shape[1] / maps[(c, PERIODS[0])].shape[0] for c in CITIES]
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(3, 3, width_ratios=ratios, height_ratios=[1, 1, 0.055],
                          left=0.05, right=0.99, top=0.95, bottom=0.09, wspace=0.05, hspace=0.08)
    for j, c in enumerate(CITIES):
        for i, p in enumerate(PERIODS):
            a = maps[(c, p)]
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(a, cmap=MAPC, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.contour(np.isfinite(a).astype(float), levels=[0.5], colors="#4a4a4a", linewidths=0.6)
            hot = a >= np.nanpercentile(a, 90)
            ax.contour(np.where(np.isfinite(a), hot.astype(float), np.nan), levels=[0.5],
                       colors=HOTLINE, linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if i == 0:
                ax.set_title(c, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(PLABEL[p], fontsize=10)
            mapbar(ax, a, 2 if c == "Limassol" else 5)
    cax = fig.add_subplot(gs[2, :])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Relative hotspot index, pooled scale (blue outlines: top 10% of each map)", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    fig.savefig(FIG / "fig5_index_maps.png", dpi=300, facecolor="white")
    plt.close(fig)


def crop(a):
    r = np.where(np.isfinite(a).any(1))[0]; c = np.where(np.isfinite(a).any(0))[0]
    return a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


def fig_resolution(period="winter2025"):
    """Native-resolution vs 100 m index for all three cities, one season.
    Colours span the 2nd to 98th percentile of all six panels, so contrast is visible."""
    lo = pd.read_csv(HI / "normalization_ranges.csv").set_index("pollutant")
    rc = pd.read_csv(HI / "resolution_check.csv").set_index(["city", "period"])
    w = {"AOD": 0.3, "CO": 0.2, "NO2": 0.2}
    maps = {}
    for city in CITIES:
        f = DS / f"{city}_{period}_downscaled.tif"
        for suf in ["_coarse", ""]:
            num = 0
            for t, wt in w.items():
                a = band(f, t + suf)
                num = num + wt * np.clip((a - lo.loc[t, "p2"]) / (lo.loc[t, "p98"] - lo.loc[t, "p2"]), 0, 1)
            maps[(city, suf)] = crop(num / sum(w.values()))
    vals = np.concatenate([m[np.isfinite(m)] for m in maps.values()])
    vmin, vmax = np.percentile(vals, [2, 98])
    ratios = [maps[(c, "")].shape[1] / maps[(c, "")].shape[0] for c in CITIES]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(3, 3, width_ratios=ratios, height_ratios=[1, 1, 0.06],
                          left=0.06, right=0.99, top=0.93, bottom=0.08, wspace=0.04, hspace=0.06)
    for j, city in enumerate(CITIES):
        for i, (suf, row) in enumerate([("_coarse", "Native (7 km; AOD 1 km)"), ("", "Downscaled, 100 m")]):
            ax = fig.add_subplot(gs[i, j])
            a = maps[(city, suf)]
            im = ax.imshow(a, cmap=MAPC, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.contour(np.isfinite(a).astype(float), levels=[0.5], colors="#4a4a4a", linewidths=0.6)
            hot = a >= np.nanpercentile(a, 90)
            ax.contour(np.where(np.isfinite(a), hot.astype(float), np.nan), levels=[0.5],
                       colors=HOTLINE, linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                jac = rc.loc[(city, period), "hotspot_jaccard"]
                ax.set_title(f"{city} (Jaccard {jac:.2f})", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(row, fontsize=10)
            n = a.shape[1]
            km = 5 if n > 120 else 2
            mapbar(ax, a, km)
    cax = fig.add_subplot(gs[2, :])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Relative hotspot index, winter 2025/26 (blue outlines: top 10% of each map)", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    fig.savefig(FIG / "fig_resolution_cities.png", dpi=300, facecolor="white")
    plt.close(fig)


def fig_sensitivity():
    s = pd.read_csv(HI / "sensitivity.csv")
    s = s[~s.variant.str.startswith("base")]
    s["col"] = s.city + "\n" + s.period.str.replace("2025", "")
    piv = s.pivot(index="variant", columns="col", values="hotspot_jaccard_vs_base")
    piv = piv[[f"{c}\n{p}" for c in CITIES for p in ["summer", "winter"]]]
    piv = piv.loc[["equal weights", "plus SO2 (0.1)", "plus O3 total column (0.2)", "without AOD", "without CO", "without NO2"]]
    piv.to_csv(TAB / "table_sensitivity_jaccard.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    im = ax.imshow(piv.to_numpy(), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, fontsize=8.5)
    ax.set_yticks(range(piv.shape[0]), [v.replace("SO2", "SO₂").replace("O3", "O₃").replace("NO2", "NO₂") for v in piv.index], fontsize=9)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else INK)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Hotspot overlap with base (Jaccard)")
    fig.savefig(FIG / "fig7_sensitivity.png", dpi=300)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    fig_skill()
    imp = fig_importance()
    var = variance_table()
    fig_index_maps()
    fig_resolution()
    fig_sensitivity()
    pd.set_option("display.width", 200)
    print(imp.round(3).to_string(index=False))
    print(var.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
