# Frozen test plan for two new regions (Luxembourg and Flanders)

Written 1 January 2027, after the Aachen analysis and before any map value for the new regions was exported.
The regions were chosen by the number of NO2 sites that share a 7 km cell and reported in 2025. No map values were used for that choice.

Domains (EPSG:3035, 203 by 203 km, no overlap with the Aachen domain or with each other)
- Luxembourg: x 4018000 to 4221000, y 2772000 to 2975000
- Flanders: x 3738000 to 3941000, y 3038000 to 3241000

Data rules
- EEA verified NO2, all site types, annual mean, coverage of at least 75% of the year.
- Sites with identical coordinates are averaged. Sites that are also in the Aachen list are removed.
- Sites need a valid value for every map compared.

Maps: the same pipeline and settings as the paper (Random Forest trained on the region's own 2025 columns; kriging with exponential covariance, 5 by 5 cells).

Combined product, formula fixed from Aachen: surface NO2 = a + b * kriged NO2 column + c * built-up fraction within 1 km. No other layer will be tried.

Main tests, 2025, each region separately
- H1. Inside 7 km cells, the 100 m Random Forest NO2 map correlates with measured deviations (Pearson r, permutation p < 0.05, two-sided).
- H2. The combined product has a lower held-out RMSE than kriging alone (5-fold by 30 km blocks, 20 repeats; 95% block-bootstrap interval of the relative difference below zero).
- H3. The combined product has a lower held-out RMSE than the Random Forest map, same rule.
- H4. Transfer. With a, b and c from Aachen 2025 and no refitting, the combined product has a lower RMSE than kriging with its own Aachen coefficients, same rule.

Secondary: the same tests in 2019 and 2022; kriging, bilinear, CO map and built-up fraction inside cells; pooled result over the three regions; NO2 degradation test at factors 2, 3 and 4 in both regions.

All results will be reported, whatever they show.
