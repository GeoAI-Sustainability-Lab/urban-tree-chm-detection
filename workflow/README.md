# Workflow

Scripts that produced the coefficients and the tables, in the order in which they run. They are kept as run, with the folders of the workspace replaced
by `data_root` (public source data), `work` (intermediate files) and `workflow` (this folder). They need the source data listed in
[`../docs/data_sources.md`](../docs/data_sources.md). For new cities, use the package in `../src/urbantreechm`.

| Script | Content |
| --- | --- |
| `new_inventories.py` | reads the public inventories of the further cities |
| `newcity.py` | windows, trees and empty positions of a city |
| `newcity2.py` | the same for the further cities, with image dates |
| `sources56.py` | building footprints and laser scanning by city |
| `fusionlib.py` | reading of the Sentinel-2 composites and map projection |
| `feat.py` | the ten inputs at any set of positions |
| `coreg_dev.py` | windows and layers for the co-registration |
| `coreg56.py` | correlation surfaces of every window |
| `coreg_more.py` | additional windows for image dates with few windows |
| `coreg_fit.py` | maximum of the mean correlation surface |
| `coreg_apply.py` | constant offsets and displacement by image date |
| `feats56.py` | inputs at the co-registered positions |
| `model.py` | additive logistic regression |
| `design56.py` | leave-one-city-out prediction and checked labels |
| `design56c.py` | table of positions, at most one empty position per map pixel |
| `stage3.py` | final models and threshold |
| `height_dev.py` | additive ridge regression of tree height |
| `height56c.py` | height model with the variance of the reference heights |
| `summary56c.py` | results by city |
| `alts56c.py` | linear model, gradient-boosted trees, released positions |
| `design56d.py` | sources and inputs left out |
| `learning56c.py` | number of training cities |
| `nested.py` | nested cross-validation |
| `coreg_free.py` | co-registration windows from a regular grid |
| `free_disp.py` | displacement from the windows of the grid |
| `free_feats.py` | inputs at these positions |
| `free_eval.py` | use without an inventory and transfer to other cities |
| `t2_feats.py` | pixels of the windows for the canopy extent |
| `t2_eval.py` | canopy extent against laser scanning |
| `export_model.py` | coefficients as plain numbers |
