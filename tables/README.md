# Derived tables

CSV files (UTF-8). "Released" is CHM v2 as published, "Co-registered" the map after the first step, and "Corrected" the result of both steps.
Detection rates and errors are given for cities that were left out of the training of their own model.

| File | Content |
| --- | --- |
| `cities.csv` | Results in the 56 cities, each left out of its own training |
| `all_trees_benchmark_cities.csv` | Results for all inventoried trees of the 25 benchmark cities |
| `image_dates.csv` | Displacement of CHM v2 by city and image date (m, toward the east and the north) |
| `heights.csv` | Tree height against airborne laser scanning by city |
| `conditions.csv` | Detection by condition of the image and by tree size |
| `inventories_benchmark_cities.csv` | Tree inventories of the 25 benchmark cities |
| `inventories_further_cities.csv` | Tree inventories of the 31 further cities |
| `laser_scanning.csv` | Reference height data and their use |
| `variants.csv` | Variants of the method |
| `transfer.csv` | Transfer from the 25 benchmark cities to the 31 further cities |
| `groups.csv` | Results by annual NDVI, month of the image and years of acquisition |
| `height_inputs.csv` | Tree height with different inputs |

Columns are described in [`../docs/data_dictionary.md`](../docs/data_dictionary.md).
