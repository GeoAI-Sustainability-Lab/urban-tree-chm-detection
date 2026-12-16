# Reproduction design

The analysis ran in stages. Each stage reads public inputs or the outputs of earlier stages and writes facts to a
register (`register/verified_facts.json`), where each fact carries its value, definition and source. Every number in
the written analysis, its tables and its figures was read from the register when the document was assembled.

This repository reproduces three stages from released tree-level or city-level data:

1. Airborne ALS check (register fact `S25.als`). `scripts/reproduce_results.py` reads one table per ALS
   acquisition in `data/als/trees/` and recomputes, with `urbantreechm.als.summarise_run`, the share of trees with
   ALS height above ground of at least 2 m within the 6 m and 10 m squares, the CHM v1 and v2 non-detection of
   confirmed and unconfirmed trees, the share of undetected trees that ALS confirms, the correlation of inventory
   and ALS height, and the non-detection of confirmed trees more than 5 m from a building by ALS height class.
2. Street-level presence check with the author as the single rater (register fact `S16a.author`). The script maps
   the labels (Y to P, A to N), computes the Wilson interval of the share of judged images with a tree in the window
   for each city and stratum, and the within-city ratios with a percentile bootstrap over trees (4,000 resamples,
   fixed seed).
3. Crown-size detection function (register fact `S26.crown_tree`). The script recomputes the summary over the 13
   background-adjusted cities from the per-city parameters: median and quartiles of the crown diameter at 50 %
   detection, the Spearman correlation with the ground sampling distance and with the crown-class interpolation, the
   median crown diameter at 90 % detection among the cities that reach it, and the coefficients of variation.

All recomputed values must equal `expected/results.json` within floating-point tolerance. The detection rule,
background adjustment, isotonic detection function and calibration functions are in `src/urbantreechm/` and are
covered by unit tests on constructed inputs in `tests/`.

The register holds 88 facts from 35 stages (0 to 34). Each fact names the stage output or the input tables it was computed
from (`source`), and its definition (`definition`). The scripts of every stage, of the rebuild of the tree-level
tables and of the figures are in `analysis/` as run (see `analysis/README.md`); they need the full tree-level tables,
which are not redistributed. The figure values in `register/figure_values/` and the tables in `tables/` were written
from the same register.

