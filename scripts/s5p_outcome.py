"""
s5p_outcome.py
Summary tables and quick-look maps from the exports of s5p_pipeline.py.

Usage:
  python scripts/s5p_outcome.py                          reads ./S5P_downscaling
  python scripts/s5p_outcome.py <path to S5P_downscaling>

Reads:
  <City>_metrics.csv, <City>_importance.csv, <City>_<period>_downscaled.tif

Writes (S5P_outcome, next to the input folder):
  verdict.csv                       one row per city and target, with a use/weak/do-not-use verdict
  <City>_<period>_<T>.png           coarse vs 100 m map, shared colour scale
  <City>_<T>_importance.png         top predictors

Verdict rule (adjust thresholds below):
  use         degradation RMSE gain over bilinear >= GAIN_USE % and block CV skill >= SKILL_USE
  weak        gain > 0
  do not use  RF does not beat bilinear

pip install numpy pandas rasterio matplotlib
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.plot import plotting_extent

import sys

try:
    from config import CITIES, DRIVE_FOLDER
except ImportError:  # running alone, e.g. in Colab
    CITIES, DRIVE_FOLDER = ["Limassol", "Perugia", "Aachen"], "S5P_downscaling"

HERE = Path(__file__).resolve().parents[1]
# Optional argument: path to the downloaded or mounted S5P_downscaling folder
IN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / DRIVE_FOLDER
OUT_DIR = IN_DIR.parent / "S5P_outcome"
PERIODS = ["summer2025", "winter2025"]
RUN = ["NO2", "CO", "SO2", "O3", "AOD"]  # same order as RUN in the GEE script
UNITS = {"NO2": "umol m-2", "CO": "mmol m-2", "SO2": "DU", "O3": "DU", "AOD": "unitless"}
LABELS = {
    "NO2": "Tropospheric NO2 column",
    "CO": "CO total column",
    "SO2": "SO2 total column",
    "O3": "O3 total column",
    "AOD": "Aerosol optical depth 550 nm",
}
COARSE_LABEL = {"AOD": "MAIAC (1 km)"}
GAIN_USE = 10.0
SKILL_USE = 0.3
TOP_N = 12

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 9,
})


def verdicts(city):
    f = IN_DIR / f"{city}_metrics.csv"
    if not f.exists():
        return []
    m = pd.read_csv(f)
    rows = []
    for t in m.target.unique():
        d = m[m.target == t]
        cv = d[d.test.str.startswith("block_cv")]
        deg = d[d.test.str.startswith("degradation")].set_index("model")
        if cv.empty or not {"rf_residual", "bilinear_baseline"} <= set(deg.index):
            continue
        rmse_rf = deg.loc["rf_residual", "rmse"]
        rmse_bil = deg.loc["bilinear_baseline", "rmse"]
        gain = 100 * (rmse_bil - rmse_rf) / rmse_bil
        skill = cv.skill_1_minus_mse_over_var.iloc[0]
        if gain >= GAIN_USE and skill >= SKILL_USE:
            verdict = "use"
        elif gain > 0:
            verdict = "weak"
        else:
            verdict = "do not use"
        rows.append({
            "city": city, "target": t, "unit": UNITS.get(t, ""),
            "cv_n": int(cv.n.iloc[0]), "cv_r": round(cv.r.iloc[0], 3), "cv_skill": round(skill, 3),
            "deg_n": int(deg.loc["rf_residual", "n"]),
            "deg_rmse_rf_residual": rmse_rf, "deg_rmse_rf_raw": deg.loc["rf_raw", "rmse"],
            "deg_rmse_bilinear": rmse_bil, "gain_vs_bilinear_pct": round(gain, 1),
            "verdict": verdict,
        })
    return rows


def read_stack(tif):
    with rasterio.open(tif) as src:
        arr = src.read().astype("float32")
        extent = plotting_extent(src)
        names = list(src.descriptions)
    arr[arr == -9999] = np.nan
    expected = [n for t in RUN for n in (t, f"{t}_resid", f"{t}_coarse")]
    if not all(names) or len(names) != arr.shape[0]:
        names = expected[: arr.shape[0]]
    return dict(zip(names, arr)), extent


def map_figure(city, period, t, bands, extent, verdict):
    fine, coarse = bands.get(t), bands.get(f"{t}_coarse")
    if fine is None or coarse is None or np.all(np.isnan(fine)):
        return
    both = np.concatenate([fine[np.isfinite(fine)], coarse[np.isfinite(coarse)]])
    vmin, vmax = np.percentile(both, [2, 98])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    panels = [(coarse, f"(a) {COARSE_LABEL.get(t, 'TROPOMI (~7 km)')}"), (fine, "(b) Downscaled (100 m)")]
    for ax, (arr, title) in zip(axes, panels):
        im = ax.imshow(arr, extent=extent, cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label(f"{LABELS[t]} ({UNITS[t]})")
    fig.suptitle(f"{city}, {period}. Verdict: {verdict}", x=0.02, ha="left")
    fig.savefig(OUT_DIR / f"{city}_{period}_{t}.png", dpi=300)
    plt.close(fig)


def importance_figures(city):
    f = IN_DIR / f"{city}_importance.csv"
    if not f.exists():
        return
    imp = pd.read_csv(f).drop(columns=["system:index", ".geo"], errors="ignore")
    for _, row in imp.iterrows():
        t = row["target"]
        s = row.drop("target").dropna().astype(float)
        s = (100 * s / s.sum()).sort_values().tail(TOP_N)
        fig, ax = plt.subplots(figsize=(5, 0.3 * len(s) + 1), constrained_layout=True)
        ax.barh(s.index, s.values, color="#4c72b0")
        ax.set_xlabel("Share of total importance (%)")
        ax.set_title(f"{city}, {t}: top predictors", loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.savefig(OUT_DIR / f"{city}_{t}_importance.png", dpi=300)
        plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    for city in CITIES:
        v = verdicts(city)
        rows += v
        vmap = {r["target"]: r["verdict"] for r in v}
        importance_figures(city)
        for period in PERIODS:
            tif = IN_DIR / f"{city}_{period}_downscaled.tif"
            if not tif.exists():
                continue
            bands, extent = read_stack(tif)
            for t in RUN:
                map_figure(city, period, t, bands, extent, vmap.get(t, "no metrics"))

    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(OUT_DIR / "verdict.csv", index=False)
        print(table[["city", "target", "cv_skill", "gain_vs_bilinear_pct", "verdict"]].to_string(index=False))
    else:
        print(f"No metrics found in {IN_DIR}.")


if __name__ == "__main__":
    main()
