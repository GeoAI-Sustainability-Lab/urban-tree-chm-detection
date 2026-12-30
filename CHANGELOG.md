# Changelog

## 2.1.0 (2026-12-30)

- Corrected: the inventory file of Tempe is of July 2024 (before: 2021). The groups by date of the inventory use this date.
- `data/positions/`: distance from the checked empty positions to the nearest canopy (`canopy_distance_m`), and more digits of the probabilities and laser scanning heights, so that every decision at the threshold and every class with a limit at 8 m can be formed again.
- `tables/`: trees by laser scanning height (`als_height_classes.csv`), more groups in `groups.csv`, and the rows that changed in a repeated run of the workflow (`repeated_run.csv`). `conditions.csv` states which limit belongs to a class, and `cities.csv` the file of a city in `data/positions/`.
- `workflow/variants.py` calculates every row of `tables/variants.csv` and `tables/transfer.csv`, and `workflow/canopy_distance.py` the distances to canopy.
- Documentation: sources of the data with their licenses and upstream sources.
- Unchanged: coefficients, threshold, probabilities, heights, displacements, and all published rates.

## 2.0.1 (2026-12-29)

- Workflow: positions are matched with the files of a city by their identifier (`workflow/positions.py`), so that the steps with windows from the regular grid and the transfer to other cities run from the start. Before, `free_eval.py` picked rows by their place in the unreduced table.
- Workflow: all modules and steps are included, with a runner (`run_all.py`), the windows of all cities (`data/windows.csv`), and tests of the matching and of the imports. The steps were run in an empty folder and compared with the published results (`workflow/README.md`). Coefficients, positions, and tables are unchanged.
- `scripts/refit_models.py` fits the models again from the positions in `data/positions/`.
- Documentation: reference data of the constant offsets, repeated positions, and use of the probabilities.

## 2.0.0 (2026-12-29)

- New package `urbantreechm` with the co-registration by image date and the additive fusion of CHM v2 with annual Sentinel-2 greenness and building footprints.
- Coefficients, sampled positions, and derived tables for 56 cities, and the scripts of the workflow.
- The files of the tree-level benchmark in 25 cities (1.0.x) are no longer part of the current version. They stay available under the tag `v1.0.1` and in its archive.

## 1.0.1 (2026-12-16)

- Revised tables and one image case.

## 1.0.0 (2026-12-16)

- First public release.
