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
| `als_height_classes.csv` | Checked trees by laser scanning height, with the numbers of detected trees |
| `inventories_benchmark_cities.csv` | Tree inventories of the 25 benchmark cities |
| `inventories_further_cities.csv` | Tree inventories of the 31 further cities |
| `laser_scanning.csv` | Reference height data and their use |
| `variants.csv` | Variants of the method |
| `transfer.csv` | Transfer from the 25 benchmark cities to the 31 further cities |
| `groups.csv` | Results by annual NDVI, month of the image, laser scanning height, years of acquisition, and date of the inventory |
| `height_inputs.csv` | Tree height with different inputs |
| `repeated_run.csv` | Rows of `variants.csv` and `transfer.csv` in which a printed value changed when the workflow was run again |

Columns are described in [`../docs/data_dictionary.md`](../docs/data_dictionary.md).
