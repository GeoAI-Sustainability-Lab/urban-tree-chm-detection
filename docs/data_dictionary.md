# Data dictionary

## `data/positions/<city>.csv.gz`

| Column | Content |
| --- | --- |
| `city`, `window` | city and number of the window of 256 x 256 map pixels |
| `image_date` | date of the satellite image behind CHM v2 at the position |
| `kind` | `tree_ge8` (inventoried tree of at least 8 m), `tree_lt8` (smaller tree), `empty` |
| `checked_als` | 1 for trees of at least 8 m and empty positions confirmed by laser scanning, in the cities with suitable data |
| `m5_released` | largest height of the released map within 5 x 5 pixels (m) |
| `m5` ... `b30` | the ten inputs at the co-registered position (see `README.md`) |
| `probability`, `height_model_m` | tree probability and height (m) from the models fitted without the city |
| `height_als_m` | laser scanning height outside buildings within 2.5 m of a tree (m) |
| `canopy_distance_m` | distance from an empty position confirmed by laser scanning to the nearest pixel with a laser scanning height of at least 2 m outside buildings (m), at least 4 m by the rule of the check |

## `data/windows.csv`

| Column | Content |
| --- | --- |
| `city`, `window` | city and number of the window, as in `data/positions/` |
| `column`, `row` | upper left pixel of the window of 256 x 256 pixels in the grid of CHM v2 (Web Mercator, 2^25 pixels around the globe, counted from 180° W and from the northern edge) |

## Tables

- Detection: share of the trees that a product shows. On the maps, a height of at least 2 m within 5 x 5 pixels. After correction, a probability above the threshold.
- False positives: share of the empty positions confirmed by laser scanning at which a product shows a tree.
- Youden index: detection minus false positives.
- `cities.csv`: `File` is the name of the city in `data/positions/`.
- `image_dates.csv`: one row for each combination of city and image date with at least three windows for the co-registration (188). `Layers` is the number of estimates that were used (0 where the two estimates differ by more than 8 m and the released position is kept), `Share` the share of the sampled positions of the city, empty for dates that hold only other inventoried trees. The sampled positions lie on 175 combinations of city and image date, 161 of them in this table.
- `als_height_classes.csv`: trees with a checked label by laser scanning height, classed before rounding. `In mean` marks the cities with at least 50 trees in the class, whose rates are averaged in `groups.csv`.
- `groups.csv`: leaf-off months are November to March north of 28° N and May to September south of 28° S. The two groups of checked labels by month hold different cities. The classes by date of the inventory use the absolute difference of the dates of inventory and image.
- `repeated_run.csv`: values of this archive (`published`) and of a repeated run of the workflow (`repeated`), see `../workflow/README.md`.
- `inventories_*.csv`: `Gap` is the date of the inventory minus the date of the image (years). Dates are of a survey, a record, a file, or a register that is kept up to date.
- `height_inputs.csv`: the height at the position is the largest height within 5 x 5 pixels.
- `heights.csv`: bias, mean absolute error, and root mean square error against laser scanning (m).
