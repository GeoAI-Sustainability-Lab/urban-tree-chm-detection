# Workflow

Scripts that produced the coefficients and the tables. They run from a folder that holds `data/` and `workflow/` of this repository, `data_root/` (source data),
and `work/` (intermediate files):

```bash
python -m pip install -r workflow/requirements.txt
python workflow/run_all.py list          # steps
python workflow/run_all.py 1 32 3        # steps 1 to 32, three cities at a time
```

Every step writes a log to `work/logs`. For new cities, use the package in [`../src/urbantreechm`](../src/urbantreechm). The models can also be fitted
again without the source data, from the positions in [`../data/positions`](../data/positions), with [`../scripts/refit_models.py`](../scripts/refit_models.py).

## Run from the start

The steps were run in an empty folder for release 2.0.1. The inventories of the further cities (step 0) and the laser scanning windows (step 2) were taken from the
original downloads, and windows of every provider were read again and agreed with them. The scripts are the same in release 2.1.0, except that step 28 now calculates
every row of `tables/variants.csv` and `tables/transfer.csv` and that step 32 is new. Both were run on the results of that run.

- Positions, inputs, displacements, heights, distances to canopy, and the threshold are equal to the published ones.
- The solver of the logistic regression stops at a tolerance, so refitted probabilities of the corrected map differ by up to 0.007 at the sampled positions and 0.02
  among all inventoried trees, and those of the variants by up to 0.02.
- Of the 36 rows of `tables/variants.csv` and `tables/transfer.csv`, 28 agree at every printed digit, and all Youden indices agree within 0.2 percentage points.
  `tables/repeated_run.csv` lists the other eight rows.
- In four of these rows, several thresholds or designs are almost equally good and another one is selected: the nested cross-validation, the fusion without
  co-registration from 25 training cities, the fusion of CHM v2 and NDVI, and the fusion without the canopy share in 30 m. Detection and false positive rate then move
  together, by about 2 points in the fusion without co-registration and by up to 0.4 points in the others. In the other four rows, no value changes by more than 0.1.

Step 28 prints the rows that differ from `tables/`, so a new run can be compared with the published values in the same way. `scripts/refit_models.py` works from
the rounded inputs in `data/positions`. It gives the same threshold, rates within 0.02 percentage points of the published ones, and probabilities within 0.01 at all
but 29 of the 306,750 positions (largest difference 0.027).

## Source data

| Source | How it is read |
| --- | --- |
| Inventories of the 25 benchmark cities | tables `data_root/inventories/<city>.csv.gz` with `row`, `lon`, `lat`, `height_m` (1 to 40 m), and `acq` (image date of CHM v2 at the tree), prepared from the files of the providers |
| Inventories of the 31 further cities | downloaded by step 0. The services of the cities may have changed since 2026-12-28 |
| CHM v2, Sentinel-2 composite, Overture Maps, laser scanning | read online from the public files and services by the steps |

The windows of all cities are listed in `data/windows.csv` (upper left pixel in the grid of CHM v2, 2^25 pixels around the globe).

## Streets and footprints

The benchmark cities were prepared before the further cities and in a slightly different way, which the scripts keep:

- Streets: those of the whole administrative area in the benchmark cities, those around the windows in the further cities. A tree at the same distance from two
  segments goes to the segment that the search tree returns first, and this depends on the segments in the tree. The positions are the same in every run.
- Building footprints: in the benchmark cities, those in the cells of 0.01 degree around the inventoried trees or the sampled positions (`newcity.by_cell`). A window
  without positions nearby then has no footprints, and only the composite is used for it. In the further cities, all footprints around the windows are used.

## Positions and their files

The first table of positions (`table56.pkl`, step 4) holds every sampled position. The empty positions of a city that share a pixel of the map are one position,
and `positions.unique_pixels` keeps the first of them in the table that all later steps use (`table56c.pkl`, step 11). Its column `i0` is the row of a position
in the first table. Every file with inputs of a city carries the city, `i0`, and the coordinates of its positions, and `positions.take` picks the records of a
table from such a file by `i0`. It stops when the city differs, or when a position is missing, repeated, or at another place.

## Steps

| Step | Script | Content | Writes to `work/` |
| --- | --- | --- | --- |
| 0 | `new_inventories.py` | public inventories of the further cities | `fusion/inv/raw_<city>.pkl` |
| 1 | `newcity.py` | windows, trees, streets, and building footprints of a city | `fusion/new/s1_<city>.pkl` |
| 2 | `als_windows.py` | laser scanning heights in the windows of 24 cities | `als/<city>_<window>.npy` |
| 3 | `newcity2.py` | trees and empty positions, inputs at the released position, image date, laser scanning height | `fusion/new/pos_<city>.pkl` |
| 4 | `design56.py` | table of all sampled positions, functions of the evaluation | `fusion/table56.pkl` |
| 5 | `coreg56.py` | correlation surfaces of every window | `fusion/coreg56_<city>.pkl` |
| 6 | `coreg_more.py` | additional windows for image dates with few windows | the same files |
| 7 | `coreg_fit.py` | maximum of the mean correlation surface | `fusion/coreg_groups.pkl` |
| 8 | `coreg_apply.py` | constant offsets and displacement by image date | `fusion/estimates.pkl`, `fusion/displacement.pkl` |
| 9 | `feats56.py` | inputs at the co-registered positions | `fusion/reg/<city>_pos.pkl` |
| 10 | `design56c.py` | table with one empty position per map pixel, models of the map terms only | log |
| 11 | `stage3.py` | final models, threshold, and height model | `fusion/table56c.pkl`, `fusion/fusion56c.pkl`, `fusion/threshold56c.json` |
| 12 | `alltrees.py` | all inventoried trees of a benchmark city | `fusion/allc/<city>.pkl` |
| 13 | `summary56c.py` | results by city | `fusion/summary56c.pkl`, `fusion/summary56c.json` |
| 14 | `height56c.py` | comparison of height models | log |
| 15 | `export_model.py` | coefficients as plain numbers | `model.json` |
| 16 | `alts56c.py` | linear model, gradient-boosted trees, released positions | `fusion/alts56c.pkl` |
| 17 | `design56d.py` | sources and inputs left out | `fusion/design56d.pkl` |
| 18 | `learning56c.py` | number of training cities | `fusion/learning56c.pkl` |
| 19 | `nested.py` | nested cross-validation | `validation/nested.pkl` |
| 20, 21 | `coreg_free.py` | co-registration windows from a regular grid, two random orders | `validation/free/<city>_<seed>.pkl` |
| 22, 23 | `free_disp.py` | displacement from the windows of the grid | `validation/disp_free_<seed>.pkl`, `validation/disp_bench_<seed>.pkl` |
| 24, 25 | `free_feats.py` | inputs at these positions | `validation/reg_free/<city>_<seed>.pkl`, `validation/reg_bench/<city>.pkl` |
| 26, 27 | `free_eval.py` | use without an inventory and transfer to other cities | `validation/free_eval_<seed>.pkl` |
| 28 | `variants.py` | every row of `tables/variants.csv` and `tables/transfer.csv`, with the thresholds | `validation/variants.json`, `validation/variants.csv`, `validation/transfer.csv` |
| 29 | `canopy_windows.py` | map, footprints, and laser scanning in the windows | `canopy/win_<city>.pkl` |
| 30 | `t2_feats.py` | pixels of the windows for the canopy extent | `canopy/t2_<city>.pkl` |
| 31 | `t2_eval.py` | canopy extent against laser scanning | `canopy/t2_result.json` |
| 32 | `canopy_distance.py` | distance from the sampled positions to the nearest canopy | `canopy/distance_<city>.pkl` |

`inventory.py`, `positions.py`, `fusionlib.py` (composites and map projection), `feat.py` (the ten inputs), `coreg_dev.py` (layers of the windows), and `model.py`
(additive models) are modules that the steps share. `sources56.py` reads title, publisher, license, and date of the inventories.
