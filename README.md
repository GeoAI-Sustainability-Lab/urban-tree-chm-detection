# urban-tree-chm-detection

Python package, model coefficients, and derived data for correcting a released global 1 m canopy height map (CHM v2 of Meta and
the World Resources Institute, built on DINOv3) at urban trees. The correction uses public layers only and needs neither the
satellite images behind the map nor a new training of the foundation model.

1. **Co-registration** (`urbantreechm.coregister`). One displacement of the map is estimated for each image date of a city by
   correlating the map with building footprints (negative sign) and with annual Sentinel-2 greenness, and is then removed.
2. **Additive fusion** (`urbantreechm.inputs`, `urbantreechm.fusion`). Ten inputs from the co-registered map, the annual NDVI, and
   the building footprints give the probability that a tree stands at a position, its height, and the contribution of each source.

Author: Yu-Chun Hsu, Department of Forestry, National Chung Hsing University, Taichung, Taiwan ([ORCID](https://orcid.org/0000-0002-6616-6906)).
Archive: https://doi.org/10.5281/zenodo.25282423 (all versions).

## Install

```bash
git clone https://github.com/GeoAI-Sustainability-Lab/urban-tree-chm-detection.git
cd urban-tree-chm-detection
python -m pip install -e ".[test]"
python -m pytest -q
```

## Use in a new city

Displacement of one image date, from windows of 512 x 512 pixels. Each window holds the map with a margin of 24 pixels on every side
(560 x 560), the building footprints (1 inside, 0 outside), and the 90th percentile of NDVI on the pixels of the map.

```python
from urbantreechm import building_surface, displacement, load_model, ndvi_surface, pixel_size

model = load_model()
offsets = model["coregistration"]["offsets"]
surfaces = {"buildings": [building_surface(chm, building) for chm, building, ndvi in windows],
            "ndvi": [ndvi_surface(chm, ndvi) for chm, building, ndvi in windows]}
d = displacement(surfaces, pixel=pixel_size(latitude), latitude=latitude, offsets=offsets)
```

`d.east` and `d.north` are meters. The co-registered map at a position is the released map at the position moved by `d`. Without an
estimate (fewer than three windows, or two estimates more than 8 m apart) both are zero and `d.layers` is 0.

Probability and height at the positions, with the map read at the moved positions:

```python
import pandas as pd
from urbantreechm import building_inputs, map_inputs, ndvi_inputs, predict

x = pd.concat([map_inputs(chm, col, row, pixel), ndvi_inputs(percentiles, u, v, cell_x, cell_y), building_inputs(building, col, row, pixel)], axis=1)
result = predict(x)          # probability, tree, height_m, contribution_map, contribution_ndvi, contribution_buildings
```

A table that already holds the ten inputs is processed from the command line with `python -m urbantreechm positions.csv result.csv`.

| Input | Content |
| --- | --- |
| `m5`, `m9` | largest map height within 5 x 5 and 9 x 9 pixels (m) |
| `c10`, `c30` | share of pixels with a map height of at least 2 m in squares of 10 and 30 m |
| `p90`, `p50`, `p10` | 90th, 50th, and 10th percentile of NDVI, ESA WorldCover 2021 Sentinel-2 composite |
| `p50m` | mean of the median NDVI over 30 m |
| `b10`, `b30` | share of building footprints in squares of 12 and 30 m |

The coefficients were fitted with trees of at least 8 m and empty positions along the streets of 56 cities. Both classes have equal
weight, so the probability refers to equal shares of trees and empty positions. `adjust_share` converts it to another share. Trees that are missing
from an inventory count as empty positions in the training, so the probabilities are conservative. They rank positions well, and estimates of the actual
share of trees may need a local calibration.

## Content

| Path | Content |
| --- | --- |
| `src/urbantreechm/` | package, with the coefficients, the threshold (0.355), and the constant offsets in `model.json` |
| `data/positions/` | 306,750 sampled positions, one file for each of the 56 cities: class, inputs, the probability and height from the model fitted without the city, and the laser scanning values used for the checks. No coordinates and no attribute of the inventories other than the class |
| `data/windows.csv` | windows in which the positions were sampled, 64 for each city |
| `data/example.csv`, `data/expected.json` | values used by the tests |
| `tables/` | derived tables, see [`tables/README.md`](tables/README.md) |
| `docs/` | method, data dictionary, and data sources |
| `workflow/` | scripts that produced the coefficients and the tables, see [`workflow/README.md`](workflow/README.md) |
| `scripts/refit_models.py` | fits the models again from `data/positions/` and compares them with the published values |

## Source data

The data are derived from the public sources below. None of the sources is redistributed here. [`docs/data_sources.md`](docs/data_sources.md) gives the
upstream sources and the terms.

| Source | License |
| --- | --- |
| CHM v2, Meta and World Resources Institute (Brandt et al., 2026, https://doi.org/10.1038/s41597-026-07882-0) | CC BY 4.0 |
| ESA WorldCover 10 m 2021 v200, annual Sentinel-2 composite (Zanaga et al., 2022, https://doi.org/10.5281/zenodo.7254221) | CC BY 4.0 |
| Overture Maps Foundation, buildings and transportation, release 2026-11-18 | ODbL 1.0 |
| Laser scanning: IGN LiDAR HD, AHN4, PNOA-LiDAR, Scottish Public Sector LiDAR, LINZ, USGS 3DEP, and Bavaria (DOM20, DGM1) | open licenses of the providers |
| Tree inventories of 56 cities, listed with publisher and license in [`tables/`](tables/README.md) | as listed |

## Licenses

Code: MIT License (`LICENSE`). Data: see [`DATA_LICENSE.md`](DATA_LICENSE.md). The source data stay under the terms of their providers.

## Funding

National Science and Technology Council, Taiwan, through the Smart Sustainable New Agriculture Research Center (SMARTer): NSTC 114-2634-F-005-002
and NSTC 114-2121-M-005-007-MY2.

## Citation and contact

Please cite the archived record of this repository (`CITATION.cff`). Contact: Yu-Chun Hsu, bigq@nchu.edu.tw.
