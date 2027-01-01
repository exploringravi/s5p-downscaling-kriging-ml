"""
ground_checks.py

Checks of the combined NO2 product that were added after the frozen tests
(Table A17). They are exploratory.

1. Satellite term: the kriged column against the native 7 km cell value.
2. Site type: a flag for traffic sites added to the product.
3. Satellite term given built-up fraction and the traffic flag.
4. Correlation inside cells of the 100 m map after removing site type.

Usage: python scripts/ground_checks.py
Writes results/checks.csv, results/checks_site_type.csv
"""
import numpy as np
import pandas as pd

import ground_common as G


def inside(z, col):
    return (z[col] - z.groupby("cell")[col].transform("mean")).to_numpy()


def partial(a, b, Z):
    rest = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return np.corrcoef(rest(a), rest(b))[0, 1]


def main():
    G.OUT.mkdir(exist_ok=True)
    rows, frames = [], []
    for region in G.REGIONS:
        for year in G.YEARS:
            d = G.frame(region, year)
            d["traffic"] = (d.station_type == "traffic").astype(float)
            d["industrial"] = (d.station_type == "industrial").astype(float)
            X = {k: d[c].to_numpy() for k, c in {
                "kriged": ["krig", "built_1km"], "native": ["native_no2", "built_1km"],
                "kriged_type": ["krig", "built_1km", "traffic"], "built_type": ["built_1km", "traffic"]}.items()}
            P, y, b = G.held_out(d, X), d.obs.to_numpy(), d.block.to_numpy()
            row = dict(region=region, year=year, traffic_share=d.traffic.mean())
            for name, model, ref in (("kriged_vs_native", "kriged", "native"),
                                     ("adding_site_type", "kriged_type", "kriged"),
                                     ("satellite_given_type", "kriged_type", "built_type")):
                row[name], row[name + "_lo"], row[name + "_hi"] = G.relative_rmse(y, P, ref, b)[model]
            rows.append(row)
            frames.append(d.assign(cell=region + d.cell))
    t = pd.DataFrame(rows)
    t.to_csv(G.OUT / "checks.csv", index=False)
    print(t.round(1).to_string(index=False))

    a, out = pd.concat(frames, ignore_index=True), []
    for year in G.YEARS:
        z = a[a.year == year]
        z = z[z.groupby("cell").obs.transform("size") > 1].reset_index(drop=True)
        o, m = inside(z, "obs"), inside(z, "rf_no2")
        Z = np.column_stack([inside(z, "traffic"), inside(z, "industrial")])
        out.append(dict(year=year, sites=len(z), r=np.corrcoef(o, m)[0, 1], r_given_site_type=partial(o, m, Z)))
    t = pd.DataFrame(out)
    t.to_csv(G.OUT / "checks_site_type.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
