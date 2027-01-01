"""
make_fig_ground.py

Figure 5: the NO2 maps against ground measurements. Run ground_tests.py first.

Usage: python scripts/make_fig_ground.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ground_common as G

INK, GREY, LINE = "#0b0b0b", "#8a8880", "#dddbd5"
REGION = {"Aachen": ("#2a78d6", "o"), "Luxembourg": ("#eb6834", "s"), "Flanders": ("#1baf7a", "^")}
MODEL = {"rf_map": ("#2a78d6", "o", "100 m NO$_2$ map"), "built_only": (GREY, "s", "Built-up fraction alone"),
         "combined": (INK, "D", "Combined product")}
MAPS = {"kriging": "Kriging", "rf_map": "100 m\nNO$_2$ map", "built_up": "Built-up\nfraction",
        "combined": "Combined\nproduct"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e"})


def panel_a(ax):
    O, M, C = [], [], []
    for region, (col, mk) in REGION.items():
        d = G.frame(region, 2025)
        d = d[d.groupby("cell").obs.transform("size") > 1]
        g = d.groupby("cell")
        o, m = d.obs - g.obs.transform("mean"), d.rf_no2 - g.rf_no2.transform("mean")
        O.append(o)
        M.append(m)
        C.append((region + d.cell).to_numpy())
        ax.scatter(m, o, s=10, color=col, marker=mk, edgecolor="none", alpha=0.4, label=f"{region} ({len(d)})", zorder=3)
    O, M, C = np.concatenate(O), np.concatenate(M), np.concatenate(C)
    # means of six groups with equal numbers of sites; intervals from resampling cells
    group = pd.qcut(M, 6, labels=False)
    rng, cells = np.random.default_rng(3), np.unique(C)
    members = [np.flatnonzero(C == c) for c in cells]
    boot = np.full((G.N_BOOT, 6), np.nan)
    for b in range(G.N_BOOT):
        i = np.concatenate([members[k] for k in rng.integers(0, len(cells), len(cells))])
        boot[b] = pd.Series(O[i]).groupby(group[i]).mean().reindex(range(6)).to_numpy()
    x = np.array([M[group == k].mean() for k in range(6)])
    y = np.array([O[group == k].mean() for k in range(6)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    span = np.array([M.min(), M.max()])
    ax.plot(span, (O @ M) / (M @ M) * span, color=INK, lw=1, ls="--", zorder=4)
    ax.vlines(x, lo, hi, color=INK, lw=2, zorder=5)
    ax.scatter(x, y, s=20, color=INK, marker="D", edgecolor="white", lw=0.7, zorder=6, label="Group mean, 95% interval")
    ax.axhline(0, color=LINE, lw=0.8, zorder=0)
    ax.axvline(0, color=LINE, lw=0.8, zorder=0)
    r = np.corrcoef(O, M)[0, 1]
    ax.text(0.98, 0.03, f"r = {r:.2f}, {len(O)} sites", transform=ax.transAxes, ha="right", fontsize=8)
    ax.set_xlabel("100 m map, deviation from cell mean (µmol m$^{-2}$)")
    ax.set_ylabel("Measured NO$_2$, deviation\nfrom cell mean (µg m$^{-3}$)")
    ax.set_title("(a) Sites sharing a 7 km cell, 2025")
    ax.set_ylim(O.min() - 2.5, O.max() + 7)
    ax.legend(frameon=False, fontsize=7.3, loc="upper left", ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0)


def panel_b(ax):
    w = pd.concat([pd.read_csv(G.OUT / "within_cells.csv"),
                   pd.read_csv(G.OUT / "within_cells_pooled.csv").assign(region="Pooled")])
    w = w[w.year == 2025]
    ax.axhline(0, color="#52514e", lw=0.8)
    for i, (region, (col, mk)) in enumerate({**REGION, "Pooled": (INK, "D")}.items()):
        z = w[w.region == region].set_index("map").loc[list(MAPS)]
        x = np.arange(len(MAPS)) + (i - 1.5) * 0.17
        ax.vlines(x, z.lo, z.hi, color=col, lw=1.5)
        ax.scatter(x, z.r, color=col, marker=mk, s=24, edgecolor="white", lw=0.5, zorder=3, label=region)
    ax.set_xticks(range(len(MAPS)), MAPS.values())
    ax.set_ylabel("Within-cell correlation r")
    ax.set_title("(b) Skill inside satellite cells, 2025")
    ax.grid(axis="y", color="#e6e4df", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.35, 0.98)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left", handletextpad=0.1, columnspacing=0.7, borderaxespad=0)


def panel_c(ax):
    h = pd.read_csv(G.OUT / "held_out.csv").set_index(["region", "year", "model"])
    ax.axhline(0, color=INK, lw=1)
    k, labels = 0, []
    for region in REGION:
        for year in sorted(G.YEARS):
            for j, (m, (col, mk, name)) in enumerate(MODEL.items()):
                z, x = h.loc[(region, year, m)], k + (j - 1) * 0.22
                ax.vlines(x, z.vs_kriging_lo, z.vs_kriging_hi, color=col, lw=1.5)
                ax.scatter(x, z.vs_kriging, color=col, marker=mk, s=24, edgecolor="white", lw=0.5, zorder=3,
                           label=name if k == 0 else None)
            labels.append(str(year))
            k += 1
        if region != "Flanders":
            ax.axvline(k - 0.5, color=LINE, lw=0.8)
        ax.text(k - 2, -0.19, region, transform=ax.get_xaxis_transform(), ha="center", fontweight="bold", fontsize=9)
    ax.set_xticks(range(k), labels)
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylabel("Held-out RMSE relative\nto kriging (%)")
    ax.set_title("(c) Surface NO$_2$ at held-out sites")
    ax.grid(axis="y", color="#e6e4df", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-46, 34)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", handletextpad=0.1)


if __name__ == "__main__":
    fig = plt.figure(figsize=(7.2, 5.9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.08, 1], width_ratios=[1, 1.25])
    panel_a(fig.add_subplot(grid[0, 0]))
    panel_b(fig.add_subplot(grid[0, 1]))
    panel_c(fig.add_subplot(grid[1, :]))
    out = G.OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_ground_tests.png", dpi=300, facecolor="white")
