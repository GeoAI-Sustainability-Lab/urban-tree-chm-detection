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

## `data/windows.csv`

| Column | Content |
| --- | --- |
| `city`, `window` | city and number of the window, as in `data/positions/` |
| `column`, `row` | upper left pixel of the window of 256 x 256 pixels in the grid of CHM v2 (Web Mercator, 2^25 pixels around the globe, counted from 180° W and from the northern edge) |

## Tables

- Detection: share of the trees that a product shows. On the maps, a height of at least 2 m within 5 x 5 pixels. After correction, a probability above the threshold.
- False positives: share of the empty positions confirmed by laser scanning at which a product shows a tree.
- Youden index: detection minus false positives.
- `image_dates.csv`: `Layers` is the number of public layers that gave an estimate, `Share` the share of the sampled positions of the city.
- `inventories_*.csv`: `Gap` is the date of the inventory minus the date of the image (years). Dates are of a survey, a record, a file, or a register that is kept up to date.
- `height_inputs.csv`: the height at the position is the largest height within 5 x 5 pixels.
- `heights.csv`: bias, mean absolute error, and root mean square error against laser scanning (m).
