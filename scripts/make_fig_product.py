"""
make_fig_product.py

Figure 6: annual NO2 in 2025 in one 49 km window per region, from the native
satellite cells, the 100 m Random Forest map and the combined product
(Equation 4). Each map is calibrated with the sites of its whole region.
Circles are the measured annual means. The window is the one that holds most
sites sharing a 7 km cell.

Needs results/held_out.csv from ground_tests.py. data/map_windows/ holds the
100 m and native NO2 maps and the built-up fraction of each window.
Usage: python scripts/make_fig_product.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ground_common as G
from kriging import ATPK, R, block_grid

COLS = [("native", "Satellite, 7 km"), ("rf_map", "Random Forest, 100 m"), ("combined", "Combined product, 100 m")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "mathtext.fontset": "stix", "font.size": 9})


def krige_pixels(region, xs, ys):
    """Annual column by area-to-point kriging at the centre of every pixel."""
    d = G.load_sites(region, 2025)
    _, rng_km = G.add_kriging(d, region, 2025)
    k = ATPK(G.N_SUB)
    k.set_range(rng_km * 1000 / G.CELL)
    g = pd.read_csv(G.DATA / f"grid_{region}_2025.csv.gz").groupby(["x", "y"]).target.mean().dropna().reset_index()
    grid, x0, y0 = block_grid(g.target.to_numpy(), (g.x // G.CELL).astype(int).to_numpy(), (g.y // G.CELL).astype(int).to_numpy())
    grid = np.pad(grid, R, constant_values=np.nan)
    u = (np.arange(G.N_SUB) + 0.5) / G.N_SUB
    px, py = [a.ravel() for a in np.meshgrid(u, u, indexing="ij")]
    off = np.arange(-R, R + 1)
    L, out, cache = 2 * R, np.full((len(ys), len(xs)), np.nan), {}
    for r, y in enumerate(ys / G.CELL):
        for c, x in enumerate(xs / G.CELL):
            ix, iy = int(x), int(y)
            win = grid[ix - x0:ix - x0 + 2 * R + 1, iy - y0:iy - y0 + 2 * R + 1]
            ok = np.isfinite(win)
            key = (round(x - ix, 4), round(y - iy, 4), ok.tobytes())
            if key not in cache:
                o = np.argwhere(ok) - R
                n = len(o)
                A = np.ones((n + 1, n + 1))
                A[n, n] = 0
                q = o[:, None] - o[None]
                A[:n, :n] = k.cbb[q[..., 0] + L, q[..., 1] + L]
                b = np.ones(n + 1)
                b[:n] = [k._cov(np.hypot(i + px - (x - ix), j + py - (y - iy))).mean() for i, j in o]
                cache[key] = np.linalg.solve(A, b)[:n]
            out[r, c] = cache[key] @ win[ok]
    return out


def main():
    held = pd.read_csv(G.OUT / "held_out.csv").set_index(["region", "year", "model"])
    data = {}
    for region in G.REGIONS:
        w_ = np.load(G.ROOT / "data" / "map_windows" / f"{region}_2025.npz")
        layer = {"NO2": w_["no2"], "NO2_coarse": w_["no2_native"], "built_frac_1km": w_["built_1km"]}
        left, top, (h, w) = float(w_["left"]), float(w_["top"]), layer["NO2"].shape
        xs, ys = left + (np.arange(w) + 0.5) * 100, top - (np.arange(h) + 0.5) * 100
        krig = krige_pixels(region, xs, ys)
        krig[~np.isfinite(layer["NO2"])] = np.nan
        d = G.frame(region, 2025)
        inside = d[d.x.between(left, left + w * 100) & d.y.between(top - h * 100, top)]
        col, row = ((inside.x - left) // 100).astype(int), ((top - inside.y) // 100).astype(int)
        gap = np.nanmax(np.abs(layer["NO2"][row, col] - inside.rf_no2))
        print(region, len(inside), "sites; largest gap between map and site table:",
              f"RF {gap:.2g}, kriging {np.nanmax(np.abs(krig[row, col] - inside.krig)):.2g},",
              f"built-up {np.nanmax(np.abs(layer['built_frac_1km'][row, col] - inside.built_1km)):.2g}")
        X, y = G.design(d), d.obs.to_numpy()
        fields = {"native": [layer["NO2_coarse"]], "rf_map": [layer["NO2"]], "combined": [krig, layer["built_frac_1km"]]}
        for m, f in fields.items():
            b = G.fit(X[m], y)
            data[region, m] = b[0] + sum(bi * fi for bi, fi in zip(b[1:], f))
        data[region, "sites"] = (col, row, inside.obs)

    vals = np.concatenate([data[r, m][np.isfinite(data[r, m])] for r in G.REGIONS for m, _ in COLS])
    vmin, vmax = np.floor(np.percentile(vals, 1)), np.ceil(np.percentile(np.concatenate([data[r, "sites"][2] for r in G.REGIONS]), 95))
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.85))
    fig.subplots_adjust(left=0.045, right=0.995, top=0.965, bottom=0.095, wspace=0.03, hspace=0.03)
    for i, region in enumerate(G.REGIONS):
        for j, (m, name) in enumerate(COLS):
            ax = axes[i, j]
            ax.set_facecolor("#dfe3e8")
            im = ax.imshow(data[region, m], cmap="YlOrBr", vmin=vmin, vmax=vmax, interpolation="nearest")
            c, r, o = data[region, "sites"]
            ax.scatter(c, r, c=o, cmap="YlOrBr", vmin=vmin, vmax=vmax, s=17, edgecolor="#1b3a6b", lw=0.8, zorder=3)
            right = region == "Aachen"
            ax.text(0.98 if right else 0.02, 0.02, f"RMSE {held.loc[(region, 2025, m), 'rmse']:.1f}", transform=ax.transAxes,
                    ha="right" if right else "left", va="bottom", fontsize=8.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.6, alpha=0.9))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=10, fontweight="bold")
            if j == 0:
                ax.set_ylabel(region, fontsize=10.5, fontweight="bold")
    ax = axes[2, 0]
    ax.plot([0, 100], [512, 512], color="black", lw=2, solid_capstyle="butt", clip_on=False)
    ax.text(50, 522, "10 km", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.5, 489.5)
    ax.set_ylim(489.5, -0.5)
    cb = fig.colorbar(im, cax=fig.add_axes([0.2, 0.06, 0.6, 0.015]), orientation="horizontal", extend="both")
    cb.set_label("Annual NO$_2$ in 2025 (µg m$^{-3}$); circles show the measured value", fontsize=9)
    (G.OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(G.OUT / "figures" / "fig_product_maps.png", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
