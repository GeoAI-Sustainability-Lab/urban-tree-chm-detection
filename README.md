# Tree-level benchmark of global 1 m canopy height maps in 25 cities

Code, derived data and the register of verified results for a tree-by-tree benchmark of two global 1 m canopy
height models (CHMs) produced with vision foundation models by Meta and the World Resources Institute: CHM v1
(self-supervised vision transformer) and CHM v2 (DINOv3 backbone). The benchmark uses 3,358,655 inventoried trees
in 25 cities. A tree is detected when the CHM maximum in a 5 × 5 pixel window centred on its inventoried position
is at least 2 m. The same rule at 25,490 between-tree midpoints gives the background rate, airborne laser scanning
(ALS) at eight sites and blinded street-level images check the inventoried positions, and recorded crown diameters
give a crown-diameter detection function that can be carried to another city.

Author: Yu-Chun Hsu, Department of Forestry, National Chung Hsing University, Taichung, Taiwan
(ORCID https://orcid.org/0000-0002-6616-6906). Archived on Zenodo: https://doi.org/10.5281/zenodo.25282423 (all
versions; v1.0.0 is https://doi.org/10.5281/zenodo.25282424). Citation metadata is in `CITATION.cff` and `.zenodo.json`.

The repository contains no original inventory records, CHM tiles, ALS tiles, building footprints or street-level
images. It provides the tree-level values of the ALS check, the image keys and labels of the street-level check,
the per-city detection-function parameters, the register of every reported value, the values behind every figure,
the derived tables, and the analysis scripts as run.

## Main quantities reproduced from the released data

`scripts/reproduce_results.py` recomputes the following from `data/` and checks every value against
`expected/results.json`:

- ALS check: nine surveys at eight sites (Wellington, Christchurch, Camden in London with two surveys, Amsterdam,
  Paris, Lyon, Bordeaux and Los Angeles County), 595,714 inventoried positions. Share of positions with a height
  above ground of at least 2 m within 6 m and 10 m squares, CHM v1 and v2 detection of ALS-confirmed and
  ALS-unconfirmed positions, and CHM v2 detection by ALS height class for trees more than 5 m from a building.
- Street-level presence check: 600 blinded Mapillary images in Taipei, Dublin, Tokyo and Los Angeles County, the
  author's labels as the single reader, Wilson intervals by stratum and within-city ratios with bootstrap intervals
  (4,000 resamples). The labels of a second reader and the consensus labels are included for the sensitivity
  analysis.
- Crown-diameter detection function: background-adjusted crown diameter at 50 % and 90 % CHM v2 detection in 13
  cities, its relation with the ground sampling distance and with the crown-class interpolation.

The other results (detection by city and version, between-tree midpoints and the ablation of the rule, season,
building shadow, taxa, composition and weight of undetected trees, cross-city transfer and local sampling) are in
the register `register/verified_facts.json` (88 facts from 35 stages (0 to 34)), the figure values and the tables. They were
computed from the full tree-level tables, which are rebuilt from the public sources with the scripts in
`analysis/`.

## Quick start

```bash
git clone https://github.com/GeoAI-Sustainability-Lab/urban-tree-chm-detection.git
cd urban-tree-chm-detection
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python scripts\verify_release.py
.venv\Scripts\python scripts\reproduce_results.py
.venv\Scripts\python -m pytest -q
```

Linux or macOS:

```bash
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python scripts/verify_release.py
.venv/bin/python scripts/reproduce_results.py
.venv/bin/python -m pytest -q
```

## Using the detection function in a new city

```python
import pandas as pd
from urbantreechm import correct_count, detection_function, local_sample_rate
from urbantreechm.als import summarise_run

# ALS check of one survey from the released table
paris = summarise_run(pd.read_csv("data/als/trees/paris.csv.gz"))
print(paris["present6"], 1 - paris["om_v2_confirmed"])

# detection function of a city: crown diameters (m), 0/1 detection (CHM window maximum >= 2 m) and the
# between-tree midpoint rate g of that city; c50 is the crown diameter at 50 % detection after background adjustment
fit = detection_function(crown_m, is_detected, g=g)
c50, flag = fit["c50"]
# expected detection of another set of trees (for example a planting list) and the implied number of trees
expected = correct_count(other_crowns_m, fit["crown_m"], fit["detection"], n_detected_on_map=n_detected)
# city detection rate and Wilson interval from a random local sample of n trees, k of them detected
p, lo, hi = local_sample_rate(k, n)
```

## Repository layout

```text
data/als/trees/          tree-level ALS and CHM values, one table per ALS survey
data/als/tiles/          ALS tiles used (URL, size, SHA-256, acquisition metadata)
data/streetview/         image keys, blinded codes, strata and labels of the street-level check
data/crown/              per-city crown-diameter detection function parameters
register/                register of verified results and the values behind every figure
tables/                  derived tables (Data S1, Tables D1-D9; supplementary Tables S1-S7) as CSV
src/urbantreechm/        detection rule, background adjustment, detection function, ALS check, calibration
scripts/                 verification and reproduction entry points
expected/                frozen numerical contract
tests/                   unit and release-contract tests
analysis/                verification chain, table rebuild, sampling, crown and figure scripts as run
docs/                    data dictionary, provenance and reproduction notes
```

Field definitions are in [`docs/data_dictionary.md`](docs/data_dictionary.md), sources and licences in
[`docs/data_provenance.md`](docs/data_provenance.md) and
[`docs/data_provenance_inventories.md`](docs/data_provenance_inventories.md), the reproduction design in
[`docs/reproducibility.md`](docs/reproducibility.md), and the stages of the analysis in
[`analysis/README.md`](analysis/README.md).

## Versions

v1.0.0 is the first public release; v1.0.1 re-selects the Lyon window of the crown-size image case and follows the revised
supplementary tables (S1–S7). See [`CHANGELOG.md`](CHANGELOG.md).

## Funding

National Science and Technology Council, Taiwan: Grant NSTC 114-2634-F-005-002 (Smart Sustainable New Agriculture
Research Center, SMARTer) and Grant NSTC 114-2121-M-005-007-MY2.

## License and citation

Code is released under the MIT License (`LICENSE`). Derived data are released under the terms in
[`DATA_LICENSE.md`](DATA_LICENSE.md); source observations keep their original provider terms. Please cite the
Zenodo record of this repository, https://doi.org/10.5281/zenodo.25282423 (`CITATION.cff`).

## Contact

Yu-Chun Hsu, Department of Forestry, National Chung Hsing University, Taichung, Taiwan · bigq@nchu.edu.tw ·
ORCID 0000-0002-6616-6906
