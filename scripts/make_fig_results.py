"""
make_fig_results.py

Figures 3 to 6 from results/tables: models and scales, kriging baselines,
predictor importance, and the share of variance inside native cells.

Usage: python scripts/make_fig_results.py [project_root]
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
TAB = ROOT / "results" / "tables"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CITIES = ["Limassol", "Perugia", "Aachen"]
TARGETS = ["NO2", "CO", "AOD"]
TL = {"NO2": "NO$_2$", "CO": "CO", "AOD": "AOD"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CITY_COL = {"Limassol": "#2a78d6", "Perugia": "#eb6834", "Aachen": "#1baf7a"}
GROUP_COL = {"meteorology": "#2a78d6", "land surface temperature": "#eb6834",
             "terrain": "#1baf7a", "surface cover": "#eda100", "emission proxies": "#e87ba4"}
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False})

# ---------------- Figure 3: downscalers against bilinear
d = pd.read_csv(TAB / "degradation_atpk.csv")
d = d[d.ref == "bilinear"]
METH = {"atpk": ("Area-to-point kriging (no predictors)", "#0b0b0b", "s"),
        "rf": ("RF + bilinear residual (Eq. 1)", "#2a78d6", "o"),
        "rf_mp": ("RF + bilinear residual, mean-preserving", "#eb6834", "D"),
        "rf_atpk": ("RF + kriged residual (ATPRK)", "#1baf7a", "^")}
fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True, constrained_layout=True)
for ax, t in zip(axes, TARGETS):
    xs = []
    for ci, c in enumerate(CITIES):
        for fi, f in enumerate([2, 3, 4]):
            xs.append(ci * 4 + fi)
    xs = np.array(xs)
    for k, (m, (name, col, mk)) in enumerate(METH.items()):
        e = d[(d.target == t) & (d.model == m)].set_index(["city", "factor"])
        y = np.array([e.loc[(c, f), "rel_pct"] for c in CITIES for f in [2, 3, 4]])
        lo = np.array([e.loc[(c, f), "lo"] for c in CITIES for f in [2, 3, 4]])
        hi = np.array([e.loc[(c, f), "hi"] for c in CITIES for f in [2, 3, 4]])
        off = (k - 1.5) * 0.17
        ax.errorbar(xs + off, y, yerr=[y - lo, hi - y], fmt=mk, ms=4.6, color=col, ecolor=col,
                    elinewidth=0.9, capsize=0, zorder=3, markeredgecolor="white", markeredgewidth=0.5, label=name)
    ax.axhspan(-2, 2, color="#f0efec", zorder=0)
    ax.axhline(0, color=INK, lw=0.9, zorder=1)
    for i in (1, 2):
        ax.axvline(i * 4 - 1, color=GRID, lw=0.8, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_title(f"({'abc'[TARGETS.index(t)]}) {TL[t]}", loc="left")
    ax.set_ylabel("RMSE vs bilinear (%)")
ax = axes[-1]
ax.set_xticks(xs, ["×2", "×3", "×4"] * 3)
for ci, c in enumerate(CITIES):
    ax.text(ci * 4 + 1, -0.22, c, transform=ax.get_xaxis_transform(), ha="center", fontsize=9.5, fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=8.5)
fig.savefig(OUT / "fig_baselines.png", dpi=300)
plt.close(fig)

# ---------------- Figure 4: models (NO2, CO, AOD)
cv = pd.read_csv(TAB / "model_cv.csv")
deg = pd.read_csv(TAB / "model_degradation.csv")
HO = pd.read_csv(TAB / "degradation_heldout.csv").drop_duplicates(["city", "target", "factor"], keep="last")
MODELS = {"rf": ("Random Forest", "#2a78d6", "o"), "gbt": ("XGBoost", "#eb6834", "s"),
          "lin": ("Linear", "#d13d8c", "D"), "rf_static": ("RF, static only", "#1baf7a", "v"),
          "rf_dynamic": ("RF, meteorology and LST only", "#7a5ac8", "^")}
fig = plt.figure(figsize=(7.2, 6.4), layout="constrained")
sub = fig.subfigures(2, 1, height_ratios=[1.1, 1])
ax = sub[0].subplots()
xs = np.array([i * 4 + j for i in range(3) for j in range(3)])
for k, (m, (name, col, mk)) in enumerate(MODELS.items()):
    q = cv[cv.model == m].set_index(["city", "target"])
    y = np.array([q.loc[(c, t), "skill"] for t in TARGETS for c in CITIES])
    lo = np.array([q.loc[(c, t), "skill_lo"] for t in TARGETS for c in CITIES])
    hi = np.array([q.loc[(c, t), "skill_hi"] for t in TARGETS for c in CITIES])
    ax.errorbar(xs + (k - 2) * 0.15, y, yerr=[y - lo, hi - y], fmt=mk, ms=4.4, color=col, ecolor=col,
                elinewidth=0.8, capsize=0, label=name, zorder=3, markeredgecolor="white", markeredgewidth=0.5)
ax.set_xticks(xs, [c[:3] for t in TARGETS for c in CITIES], fontsize=8)
for i, t in enumerate(TARGETS):
    ax.text(i * 4 + 1, -0.2, TL[t], transform=ax.get_xaxis_transform(), ha="center", fontsize=10, fontweight="bold")
    if i:
        ax.axvline(i * 4 - 1, color=GRID, lw=0.8, zorder=0)
ax.set_ylim(-0.12, 1.02)
ax.axhline(0, color=INK2, lw=0.7)
ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
ax.set_ylabel("Blocked cross-validation skill")
ax.set_title("(a) Cross-validation skill, 95% block-bootstrap intervals", loc="left")
ax.legend(ncol=5, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.27), handletextpad=0.3, columnspacing=0.9)
axs = sub[1].subplots(1, 3, sharey=True)
deg["factor"] = (deg.coarse_km / deg.fine_km).round().astype(int)
piv = deg.pivot_table(index=["city", "target", "factor"], columns="model", values="rmse")
for ax, t in zip(axs, TARGETS):
    for m, key in [("rf", "rf_residual"), ("gbt", "gbt_residual"), ("lin", "lin_residual")]:
        name, col, mk = MODELS[m]
        for c, ls in zip(CITIES, ["-", "--", ":"]):
            e = piv.loc[(c, t)]
            y = (e[key] / e["bilinear"] - 1) * 100
            ax.plot(e.index, np.clip(y, -40, 100), color=col, ls=ls, marker=mk, ms=3.4, lw=1.1,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    for c in CITIES:
        e = HO[(HO.target == t) & (HO.city == c)].sort_values("factor")
        ax.plot(e.factor, np.clip(e.rel_pct, -40, 100), ls="none", marker="o", ms=6, mfc="none", mec=INK, mew=0.9, zorder=4)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.axhspan(-2, 2, color="#f0efec", zorder=0)
    ax.set_title(TL[t], fontsize=10)
    ax.set_xticks([2, 3, 4])
    ax.set_xlabel("Aggregation factor")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
axs[0].set_ylim(-40, 100)
axs[0].set_ylabel("RMSE vs bilinear (%)")
h = [Line2D([], [], color=MODELS[m][1], marker=MODELS[m][2], lw=1.1, label=MODELS[m][0]) for m in ["rf", "gbt", "lin"]]
h += [Line2D([], [], ls="none", marker="o", mfc="none", mec=INK, ms=6, label="RF, held out")]
h += [Line2D([], [], color=INK2, ls=ls, lw=1.1, label=c) for c, ls in zip(CITIES, ["-", "--", ":"])]
sub[1].legend(handles=h, ncol=4, fontsize=8, loc="outside lower center")
sub[1].suptitle("(b) Degradation test with the bilinear residual; below 0 beats bilinear, grey band = tie (±2%)",
                x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.savefig(OUT / "fig_models_scales.png", dpi=300)
plt.close(fig)

# ---------------- Figure 5: importance
df = pd.read_csv(TAB / "table_importance_by_group.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, constrained_layout=True)
order = ["meteorology", "land surface temperature", "terrain", "surface cover", "emission proxies"]
for ax, c in zip(axes, CITIES):
    e = df[df.city == c].set_index("target").loc[TARGETS]
    b = np.zeros(3)
    for g in order:
        ax.bar(np.arange(3), e[g], 0.65, bottom=b, color=GROUP_COL[g], label=g, edgecolor="white", linewidth=1, zorder=3)
        b += e[g].to_numpy()
    ax.set_xticks(np.arange(3), [TL[t] for t in TARGETS])
    ax.set_title(c, loc="left")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Share of total importance")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=5, fontsize=7.8)
fig.savefig(OUT / "fig3_importance_groups.png", dpi=300)
plt.close(fig)

# ---------------- Figure 6: within-cell variance
v = pd.read_csv(TAB / "table_within_cell_variance.csv")
fig, ax = plt.subplots(figsize=(7.2, 2.7), constrained_layout=True)
x = np.arange(3)
w = 0.26
for i, c in enumerate(CITIES):
    e = v[v.city == c].groupby("target").share_var_within_native.agg(["mean", "min", "max"]).reindex(TARGETS)
    ax.bar(x + (i - 1) * w, e["mean"], w * 0.9, color=CITY_COL[c], label=c, zorder=3)
    ax.errorbar(x + (i - 1) * w, e["mean"], yerr=[e["mean"] - e["min"], e["max"] - e["mean"]],
                fmt="none", ecolor=INK2, lw=0.8, capsize=2, zorder=4)
ax.set_xticks(x, [TL[t] for t in TARGETS])
ax.set_ylabel("Share of 100 m variance\nwithin native cells")
ax.set_ylim(0, 1)
ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
ax.legend(ncol=3, loc="upper right", fontsize=8.5)
fig.savefig(OUT / "fig4_within_cell_variance.png", dpi=300)
plt.close(fig)
print("ok")
