# Analysis scripts as run

These are the scripts that produced every value in the register `register/verified_facts.json`. They are released
as run so that each step can be read and checked; absolute paths of the analysis workspace were replaced by relative
folder names (`data_root/` for the tree-level tables and downloaded layers, `raw_inventories/` for the inventories as
served, `project/` for the project folder). The scripts read the full tree-level tables, which are rebuilt from the
public inventories and the CHM tiles (`rebuild/`) and are not redistributed here; the reproduction of the released
subsets runs from `scripts/` without them. Street-level images were read through the Mapillary Graph API with an
access token that the scripts load from a local file that is not part of the repository.

## Folders

| Folder | Content |
| --- | --- |
| `verify/` | verification chain: one script per stage, `vlib.py` (shared loading and masks), `leafhabit.py`, `taxa.py`, `make_register.py` (merges the stage outputs into the register) and `run_all.sh` |
| `rebuild/` | rebuild of the tree-level tables: CHM v1 and v2 window maxima and Overture Maps buildings (`overture_extract.py`, `enrich_tables.py`, `run_main_v37.sh`) |
| `sampling/` | between-tree midpoints, window shifts and the 10 m product samples |
| `als/` | ALS sampling at the inventoried positions and its summary |
| `crown/` | crown diameters from the inventories as served, the per-tree crown table and the detection function |
| `figures/` | figure scripts (`figs6_*.py` on `f6base.py`, `figkit.py`, `fig_style.py`) and the image-case, orthophoto and CHM-chip helpers |

## Stages and register facts

| Stage | Script | Facts | Definition of the first fact |
| --- | --- | --- | --- |
| 0 | `verify_00_sources.py`, `verify_00b_barcelona.py` | `S0.sources`, `S0.koppen`, `S0.barcelona` | full-file SHA-256 and byte size of every input table and producing script |
| 1 | `verify_01_omission.py` | `S1.city`, `S1.height_curves`, `S1.summary`, `S1.curve_shape` | per-city analysis population and omission; om_vK = share of trees with CHM vK max(5x5 m) < 2 m; _ge8/_ge12 restrict to inventory height >= 8/12 m … |
| 2 | `verify_02_shadow.py` | `S2.shadow`, `S2.groups` | per city: share of trees with a sunward / anti-solar building flag; v2 omission with neither flag, with sunward flag, with anti-solar flag; logistic … |
| 3 | `verify_03_blocks.py` | `S3.blocks`, `S3.contrasts` | acquisition blocks with >= 3000 trees per city: size, leaf-off flag (calendar rule), reference flag, v2 omission overall, >= 8 m and >= 12 m |
| 4 | `verify_04_leafhabit.py` | `S4.pooled`, `S4.within_city`, `S4.lookup` | pooled logistic model with city fixed effects on D and E trees; OR_leafoff_E = leaf-off OR for evergreen trees, OR_leafoff_D = for deciduous trees … |
| 5 | `verify_05_s2blocks.py` | `S5.blocks`, `S5.model` | per acquisition block (>= 3000 trees): v2 omission of trees >= 8 m, NDVI ratio r, seasonal amplitude A, A(1-r), block covariates |
| 6 | `verify_06_reference.py` | `S6.planting`, `S6.planting_curve`, `S6.lidar` | planting-year join: share planted after the acquisition year (post), v2 omission of all / post / pre trees, >= 8 m and >= 12 m before and after … |
| 7 | `verify_07_height.py` | `S7.city`, `S7.summary`, `S7.lookup_chm`, `S7.correction` | height error of detected trees per city and CHM version: bias = mean(CHM - inventory), MAE, RMSE, r, slope = OLS of CHM on inventory, slope_upper = 1 … |
| 8 | `verify_08_transfer.py` | `S8.loco`, `S8.local`, `S8.ht` | LOCO prediction of city omission rates; r_ci = percentile bootstrap over cities (2000 resamples, seed 20261020); auc = within-city AUC of the LOCO … |
| 9 | `verify_09_sensitivity.py` | `S9.definition`, `S9.solar`, `S9.buildings` | omission under alternative definitions; rho = Spearman rank correlation of city omission rates between definitions; diff = range of (alternative - … |
| 10 | `verify_10_crosscheck.py` | `S10.omission_sql`, `S10.shadow_nr`, `S10.dublin_nr`, `S10.chm_reread` | city omission recomputed with DuckDB SQL from the CSV tables; max_abs_diff over cities and both statistics |
| 11 | `verify_11_products.py` | `S11.gfch` | GLAD GFCH 2019 (30 m; mosaics cover 52 S to 52 N) at the registered tree points; cities_outside_extent = cities north of the product extent: … |
| 12 | `verify_12_streetview.py` | `S12.streetview` | Mapillary semantic segmentation (nature--vegetation) area fraction in the crown window of images looking at sampled trees >= 8 m; per city the score … |
| 13 | `verify_13_union.py` | `S13.union` | Omission (window maximum < 2 m) under v1, v2 and their union per city and height stratum; gain = v2 omission minus union omission; share of trees … |
| 14 | `verify_14_attribution.py` | `S14.attribution` | Per-city HistGradientBoosting omission model with 5-fold AUC; mean |SHAP| (TreeExplainer) summed by feature group and normalised; group permutation … |
| 15 | `verify_15_vif.py` | `S15.vif` | Variance inflation factors of the covariates of the per-city shadow model and of the pooled leaf-habit model (main effects only), design matrix with … |
| 16 | `verify_16_presence.py`, `verify_16b_author.py`, `verify_16b_compare.py`, `verify_16c_consensus.py`, `verify_16e_round2.py` | `S16.presence`, `S16a.author` | Blind visual check of tree presence at the recorded position in Mapillary images within 3 years of the CHM acquisition date (Los Angeles County: of … |
| 17 | `verify_17_trunks.py` | `S17.trunks` | Taipei inventory trees covered by >= 2 Mapillary 360-degree panoramas (2022+, 4-20 m): trunk rays from Grounding DINO + SAM 2.1 masks (street-view … |
| 18 | `verify_18_heightmix.py` | `S18.heightmix` | City-level CHM v2 height bias of detected trees against the inventory height composition (numeric-height cities): sign of the class biases, v2 minus … |
| 19 | `../sampling/gap_sample.py`, `verify_19_specificity.py` | `S19.specificity` | CHM v2 at control positions: share with window maximum >= 2 m for square windows of 1 to 17 pixels at sampled trees, at gap midpoints (tree pairs … |
| 20 | `../crown/02_build_crown.py`, `verify_20_crown.py` | `S20.crown` | cities whose inventory records crown diameter (>= 3,000 trees with a valid value): v1 / v2 detection by crown-diameter bin (m), crown diameter at 50% … |
| 21 | `verify_21_composition.py` | `S21.composition`, `S21.version`, `S21.height50`, `S21.time`, `S21.palms`, `S21.scene`, `S21.shadow_test`, `S21.half_height` | trees omitted by CHM v2 partitioned in fixed order: height < 8 m; >= 8 m deciduous imaged leaf-off; >= 8 m with a sun-side building flag; >= 8 m none … |
| 22 | `../sampling/eth_sample.py`, `verify_22_tenmetre.py` | `S22.eth10` | ETH Global Canopy Height 2020 (10 m) at the registered trees: share of trees in pixels without a height (share_nodata), with a pixel height >= 3 m … |
| 23 | `verify_23_baselines.py` | `S23.loco_null`, `S23.height_shift` | city omission of trees >= 8 m and >= 12 m: mean absolute error of the leave-one-city-out model of stage 8 and of the mean of the other cities; se200 … |
| 24 | `verify_24_v22.py` | `S24.crown_gsd`, `S24.crown_adj`, `S24.crown_gain`, `S24.crown_area`, `S24.window` |  |
| 25 | `../als/als_pipeline.py`, `../als/als_summary.py`, `verify_25_v24.py` | `S25.als` | Airborne LiDAR check of the inventory: ALS-confirmed = maximum height above ground (DSM - DTM, IGN MNH, 3DEP HAG) >= 2 m within the 6 x 6 m window … |
| 26 | `../crown/dl_raw.py`, `../crown/crown_pertree.py` | `S26.crown_tree` | Crown diameter at 50 % / 90 % CHM v2 detection from an increasing isotonic regression of per-tree detection on the raw crown diameter (linear between … |
| 27 | `verify_27_cases.py` | `S27.coverage`, `S27.genus`, `S27.species`, `S27.summary`, `S27.crown`, `S27.names` | share of trees of the analysis population with a scientific genus and species (taxa.taxon), per city and pooled |
| 28 | `verify_27_cases.py` | `S28.cases` | windows of the four Discussion image cases (Fig. 9): rule, candidate count, city reference rate of every group, the five best windows and the counts … |
| 29 | `verify_29_height_class.py` | `S29.height_class` | CHM v2 detection (window maximum >= 2 m) by inventory height class (1-4, 4-8, 8-12, 12-16, 16-20, 20-40 m) per city; summary over the cities with >= … |
| 30 | `verify_30_review.py` | `S30.pooled`, `S30.season`, `S30.crown_loco`, `S30.count_local`, `S30.fill` | CHM v2 detection over all trees of the 25 cities pooled (detected / n) beside the city median; trees whose inventory height equals a class boundary … |
| 31 | `../rebuild/overture_extract.py`, `verify_31_overture.py` | `S31.main`, `S31.solar`, `S31.buildings`, `S31.receipts` | model of stage 2 with building flags and H/W rebuilt from Overture 2026-11-18.0 (one fill rule, see stage docstring); registered = S2.shadow (release … |
| 32 | `../rebuild/run_main_v37.sh`, `../rebuild/enrich_tables.py`, `verify_32_barcelona.py` | `S32.barcelona`, `S32.rebuild` | B (Barcelona street register only) against A (full population), both on the rebuilt tables; numbers of the manuscript text that differ |
| 33 | `../sampling/shift_sample.py`, `verify_33_ablation.py` | `S33.window`, `S33.threshold`, `S33.shift`, `S33.example` | window-size ablation: share of window maxima >= 2 m at sampled trees (t) and between-tree midpoints (g) for windows of 1-17 px; separation 100(t-g); … |
| 34 | `../sampling/gap_points_v38.py`, `../sampling/gap_v1_sample.py`, `verify_34_version.py` | `S34.gap_version`, `S34.als_version`, `S34.version_gain` | CHM v1 and CHM v2 under the rule (5 x 5 pixel maximum >= 2 m) at the 4,000 sampled trees per city (stored maxima) and at the between-tree midpoints … |
