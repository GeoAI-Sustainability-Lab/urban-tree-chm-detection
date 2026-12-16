# Data dictionary

## data/als/trees/{acquisition}.csv.gz

One row per tree of the analysis population of the city (inventory height 1 to 40 m, both CHM versions sampled,
records marked as vacant sites, stumps or dead trees removed).

| Field | Unit | Definition |
| --- | --- | --- |
| `tree_idx` | – | Row index of the tree in the city analysis table (stable identifier within the city) |
| `height_m` | m | Inventory height (empty for Amsterdam and Los Angeles County) |
| `v1_max5`, `v2_max5` | m | Maximum of CHM v1 and CHM v2 in the 5 by 5 pixel window centred on the recorded position |
| `far5` | 0/1 | 1 when the tree is more than 5 m from the nearest building footprint |
| `als_max6`, `als_max10` | m | Maximum ALS height above ground (DSM minus DTM, or the provider's height-above-ground product) within the 6 m and 10 m squares centred on the recorded position; empty where the acquisition does not cover the tree |

A tree is detected when the window maximum is at least 2 m and confirmed by ALS when `als_max6` is at least 2 m.
The ALS height class of a confirmed tree is `als_max6` in the classes 2–4, 4–8, 8–12, 12–16, 16–20 and 20 m or more.

## data/als/tiles/{acquisition}.jsonl

One line per ALS tile: tile identifier, file URLs with byte size and SHA-256 digest, and the acquisition metadata
provided with the tile (dates, mission, edition) where available.

## data/streetview/

| File | Fields |
| --- | --- |
| `cells.csv` | `code` (blinded code shown to raters), `city`, `stratum`, `image_id` (Mapillary key), `captured`, `dt_days` (days between image and CHM acquisition), `dist_m` (camera to tree), `camera_type`, `round` |
| `labels_author.csv` | `code`, `label` (P tree in the window, N no tree, U not judgeable; Y and A are P and N with a note), `first_label`, `edits`, `seconds` |
| `labels_claude.csv` | `code`, `label` of the second, independent rater |
| `labels_consensus.csv` | `code`, `consensus` after the first round, `r2_code`, `consensus_r2`, `final` |
| `round2_cells.csv`, `round2_labels_*.csv` | Second-image round and the 60 re-coded repeat images (`kind` = `rep`) |

Strata: `detected`, `omitted` (not detected, no sun-side building flag), `omitted_sunward` (not detected, sun-side
flag) in Taipei; `detected` and `omitted` in Dublin and Tokyo; `lidar_present` and `lidar_unconfirmed` in Los Angeles
County.

## data/crown/crown_function_by_city.json

Per city: `kind` of crown record, `n` trees with a crown diameter, `coverage`, `g` (between-tree midpoint rate), `gsd_m`,
`median_crown`, crown diameter at 50 % detection observed (`c50_raw`) and background-adjusted (`c50_adj`), at 90 %
background-adjusted (`c90_adj`), flags (`ok`, `left` when the smallest crown already reaches the level, `not_reached`),
and the crown-class interpolation (`c50_adj_bins`, `c90_adj_bins`).

## register/verified_facts.json

Every reported value as a fact with `value`, `definition`, `source` and class. `register/figure_values/` holds the
values drawn in each figure.
