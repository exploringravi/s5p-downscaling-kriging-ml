# Kriging and machine learning for downscaling satellite air-quality data to 100 m

Code and data for the paper of the same title (Pandey et al., in preparation).

The study downscales Sentinel-5P TROPOMI NO2 and CO (7 km) and MAIAC aerosol optical depth (1 km) to 100 m for Limassol, Perugia and Aachen. It compares Random Forest with area-to-point kriging, and tests the 100 m NO2 detail against ground measurements in three regions.

## Reproduce the ground tests (about 2 minutes, no account needed)

The inputs are in this repository (7 MB).

```
pip install numpy pandas scipy pyproj matplotlib
python scripts/ground_tests.py
python scripts/ground_checks.py
python scripts/check_reproduction.py
python scripts/make_fig_ground.py
python scripts/make_fig_product.py
```

This gives Tables 9, 10, 11, A14, A16 and A17 and Figures 5 and 6. `check_reproduction.py` compares the output with the values behind the paper.

## Folders

| Folder | Content |
|---|---|
| `scripts/` | all code |
| `data/ground_test/` | NO2 at each site, map values, and the monthly 7 km NO2 fields |
| `data/map_windows/` | the 49 km windows of Figure 6: 100 m and native NO2, built-up fraction |
| `data/used_sites.csv` | EEA sites drawn in Figure 1 |
| `eea_obs/` | site lists and annual means from EEA data |
| `docs/` | the frozen test plan and the frozen Aachen coefficients |
| `results/reference/` | the values behind the paper |

Columns of `data/ground_test/sites.csv`: `obs` is annual NO2 (ug m-3), `agg` is the record type (`hour`, `day`, or `var` for passive samplers), `cover` is the share of the year with data, `rf_no2` and `rf_co` are the 100 m maps, `native_no2` is the 7 km cell value (umol m-2), and `built_1km` is built-up fraction within 1 km. `built_1km_tiled` is the same quantity as first exported, tile by tile (see below).

## Full workflow

Steps 1 and 2 need a Google Earth Engine project, a Google Drive folder and several hours. Set `PROJECT` and `USER` in `scripts/config.py`, or the variables `EE_PROJECT` and `EE_ASSET_ROOT`. Upload the three city boundaries as Earth Engine assets under the names in `config.py`. Run everything from the repository folder.

| Step | Command | Output |
|---|---|---|
| 1. Maps | `python scripts/check_setup.py`, then `python scripts/s5p_pipeline.py` | 100 m maps, Table A1 |
| 2. Tables from Earth Engine | `python scripts/eea_download.py 2025` and `2026`, then `export_tables.py`, `export_grid_years.py`, `export_sites.py`, `export_regions.py` | 7 km tables, values at stations and sites |
| Download | `python scripts/download_drive.py` | files in `S5P_downscaling/` |
| 3. Cross-validation, learners | `python scripts/extra_analysis.py .` | Figure 3, Tables A3 and A9 |
| 4. Kriging baselines | `python scripts/degradation_atpk.py . <region> <target> [year]` | Figure 4, Tables 6, A11 and A15 |
| 5. Held-out and tuning | `degradation_heldout.py`, `rf_tuning.py` | Tables A10 and A12 |
| 6. Texture | `python scripts/texture_diagnostics.py . years`, `python scripts/map_checks.py .` | Tables 8, A2, A4 and A6, Section 4.5 |
| 7. Stations by season | `validate_stations.py`, `station_bootstrap_blocks.py` | Tables 4 and A5 |
| 8. Hotspot index | `python scripts/build_hotspot_index.py .` | Figures 7, 8 and A3, Tables 12 and A7 |
| 9. Ground tests | `site_means.py`, `prepare_ground_data.py`, `export_built_layer.py`, `ground_tests.py`, `ground_checks.py` | Tables 9 to 11, A14, A16 and A17 |
| 10. Figures | `make_study_area.py`, `make_flowchart.py`, `make_figures.py`, `make_fig_results.py`, `make_fig_ground.py`, `make_fig_product.py` | all figures, Table 7 |

`kriging.py` holds the area-to-point kriging (Equation 2) and `ground_common.py` the tests inside satellite cells and the combined product (Equation 4).

`street_route_check.py` needs the record of the Limassol walk, which belongs to another paper and is not included here.

## The frozen test plan

`docs/frozen_test_plan.md` was written before any map value for Luxembourg and Flanders was exported. It is unchanged.

One detail differs between the plan and the later tests. The Aachen coefficients were frozen on 150 sites. Seven more sites lie in edge cells of the domain that are missing from the exported 7 km table. A missing-data filter on unused columns removed them at first, and the final tests include them (157 sites). `ground_tests.py` repeats the frozen fit on the 150 sites. Fitting on all 157 sites does not change the outcome of test 4 in either region.

## Built-up fraction at tile edges (corrected in version 1.1.0)

`s5p_pipeline.py` exports the static layers in tiles of 50 or 70 km. Averages over 1 to 2 km were computed inside each tile, so windows near a tile edge were cut. In version 1.0.0 this affected `built_1km` at 18 of 699 sites, by 0.03 at most. `export_built_layer.py` computes the layer in one piece, and all ground tests now use it. No conclusion changed: held-out RMSE differences moved by 0.1 percentage points, and the largest change in a correlation was 0.02.

The Random Forest maps still use the tiled predictors. Without the 22 sites that lie within 1.8 km of a tile edge, the pooled correlation of the 100 m map inside satellite cells in 2025 is 0.22 (0.10 to 0.33), against 0.25 with all 362 sites. The frozen Aachen coefficients were fitted with the tiled values and are unchanged.

## What was checked before the release

Scripts run again from a clean copy, with the same result as in the paper: `site_means.py` (135 sites), `prepare_ground_data.py`, `ground_tests.py`, `map_checks.py`, `texture_diagnostics.py`, `build_hotspot_index.py`, `station_bootstrap_blocks.py`, and `degradation_atpk.py` (Luxembourg NO2, 2019). `degradation_heldout.py` and `rf_tuning.py` were run for Aachen NO2 and agree within 0.4 percentage points; Random Forest results change slightly between scikit-learn versions. The Earth Engine and download scripts were only tested for loading, because a full run takes hours.

Tables 10 and 11 were also recomputed with separate code that shares no function with this repository: another kriging solver, folds that leave one 30 km block out at a time, and other random seeds. Every conclusion was the same.

## Data sources

Sentinel-5P, MAIAC, ERA5-Land and the land-surface layers were read from Google Earth Engine (identifiers in Table A8 of the paper). NO2 measurements are verified data of the European Environment Agency air quality download service. Please acknowledge these providers when you reuse the data. Coastlines in Figure 1 come from Natural Earth.

## Licence

Code (`scripts/`): MIT, see `LICENSE`.

Derived tables (`results/reference/`, and the map values in `data/ground_test/`): Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/). The NO2 measurements and site lists come from the European Environment Agency and the satellite fields from the Copernicus programme. Their own terms apply, and both ask for the source to be named.

## Funding

MuSIC Doctoral Network, European Union Horizon Europe, Marie Sklodowska-Curie grant agreement No. 101073357.
