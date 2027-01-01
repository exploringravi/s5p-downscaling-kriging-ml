"""
ground_tests.py

Runs every test of the NO2 maps against ground measurements and writes
  results/within_cells.csv         Table 10, Table A14, Figure 7b
  results/within_cells_pooled.csv  Table 10, Table A14
  results/held_out.csv             Table 11, Table A16 (tests 2 and 3), Figure 7c
  results/transfer.csv             Table A16 (test 4)
  results/ranking.csv              Table 9

No Earth Engine account is needed. The inputs are in data/ground_test/.
The coefficients frozen from Aachen 2025 are in docs/frozen_coefficients_aachen2025.json.

Usage: python scripts/ground_tests.py        (about 1 minute)
"""
import json

import numpy as np
import pandas as pd

import ground_common as G

MAPS = {"rf_map": "rf_no2", "kriging": "krig", "bilinear": "bilinear", "co_map": "rf_co", "built_up": "built_1km"}


def check_frozen(d, frozen):
    """The plan was frozen on the 150 Aachen sites whose 7 km cell is in the
    exported grid table. Seven more sites lie in edge cells of the domain and
    were added to the tests later. It also used the built-up fraction computed
    tile by tile (built_1km_tiled); the tests use the layer computed in one
    piece (see README). This repeats the frozen fit exactly."""
    g = pd.read_csv(G.DATA / "grid_Aachen_2025.csv.gz")
    q = d[d.cell.isin(set(G._label(g.x, g.y, G.CELL)))]
    X = G.design(q.assign(built_1km=q.built_1km_tiled))
    assert len(q) == 150, len(q)
    for m in frozen:
        assert np.allclose(G.fit(X[m], q.obs.to_numpy()), frozen[m], rtol=1e-6), m
    print("  frozen coefficients reproduced from", len(q), "sites")


def main():
    G.OUT.mkdir(exist_ok=True)
    frozen = json.loads((G.ROOT / "docs" / "frozen_coefficients_aachen2025.json").read_text())
    frozen = {"combined": frozen["combined"], "kriging": frozen["kriging"],
              "rf_map": frozen["rf"], "built_only": frozen["built"]}
    within, held, transfer, rank, pooled = [], [], [], [], {y: [] for y in G.YEARS}

    for region in G.REGIONS:
        for year in G.YEARS:
            d = G.frame(region, year)
            y, X, tag = d.obs.to_numpy(), G.design(d), dict(region=region, year=year)
            print(region, year, len(d), "sites", flush=True)
            P = G.held_out(d, X)

            d["combined"] = P["combined"]
            for name, col in {**MAPS, "combined": "combined"}.items():
                within.append(dict(**tag, map=name, **G.within_cells(d, col)))
            pooled[year].append(d.assign(cell=region + d.cell))

            vs = {r: G.relative_rmse(y, P, r, d.block.to_numpy()) for r in ("kriging", "rf_map", "built_only")}
            for m, v in P.items():
                row = dict(**tag, n=len(d), model=m, rmse=np.sqrt(np.mean((v - y) ** 2)),
                           r2=1 - np.mean((v - y) ** 2) / y.var(), bias=(v - y).mean())
                for r in vs:
                    row[f"vs_{r}"], row[f"vs_{r}_lo"], row[f"vs_{r}_hi"] = vs[r][m]
                held.append(row)

            Q = {m: G.predict(frozen[m], X[m]) for m in frozen}
            t = G.relative_rmse(y, Q, "kriging", d.block.to_numpy())
            for m, v in Q.items():
                transfer.append(dict(**tag, model=m, rmse=np.sqrt(np.mean((v - y) ** 2)),
                                     vs_kriging=t[m][0], vs_kriging_lo=t[m][1], vs_kriging_hi=t[m][2]))
            if region == "Aachen" and year == 2025:
                check_frozen(d, frozen)
            rank.append(dict(**tag, **G.ranking(d)))

    for year in G.YEARS:                                   # Perugia: ranking, and a small test inside cells
        d = G.frame("Perugia", year)
        rank.append(dict(region="Perugia", year=year, **G.ranking(d)))
        within.append(dict(region="Perugia", year=year, map="rf_map", **G.within_cells(d, "rf_no2")))

    pool = [dict(year=year, map=name, **G.within_cells(pd.concat(pooled[year], ignore_index=True), col))
            for year in G.YEARS for name, col in {**MAPS, "combined": "combined"}.items()]

    for name, rows in dict(within_cells=within, within_cells_pooled=pool, held_out=held,
                           transfer=transfer, ranking=rank).items():
        t = pd.DataFrame(rows)
        t.to_csv(G.OUT / f"{name}.csv", index=False)
        print(f"\n== {name}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
