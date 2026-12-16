# Data license and source boundaries

The code in this repository is released under the MIT License (`LICENSE`). The derived data are released as
follows, to the extent that the author holds the relevant rights. The grants below do not replace or broaden the
terms of the sources from which the values were derived.

| Folder | Content | License |
| --- | --- | --- |
| `data/als/trees/` | Tree-level values for the ALS check: CHM window maxima, ALS height maxima, a building-distance flag and, where the inventory licence allows, the inventory height | Open Database License 1.0 (ODbL) |
| `data/als/tiles/`, `data/als/acquisitions.json` | Tile URLs, sizes, SHA-256 digests and acquisition metadata | CC BY 4.0 |
| `data/streetview/` | Mapillary image keys, capture dates, blinded codes, strata and labels (no images) | CC BY-SA 4.0 |
| `data/crown/`, `register/`, `expected/` | Per-city and aggregate values, the register of verified results and the figure values | CC BY 4.0 |
| `tables/` | Derived tables (Data S1, Tables D1–D9; supplementary Tables S1–S6) | CC BY 4.0 |
| `analysis/`, `src/`, `scripts/`, `tests/` | Code | MIT License (`LICENSE`) |

The tree-level ALS tables are released under ODbL because they combine values derived from two ODbL sources, the
Overture Maps buildings theme (building-distance flag) and the Paris tree inventory (inventory heights of the Paris
table). The other sources of these tables are compatible with ODbL redistribution under attribution:

- CHM v1 and CHM v2: Meta and World Resources Institute, High Resolution Canopy Height Maps, CC BY 4.0.
- ALS: Land Information New Zealand (CC BY 4.0), Environment Agency (Open Government Licence v3.0), AHN via PDOK
  (CC0 1.0), IGN LiDAR HD (Licence Ouverte 2.0), USGS 3D Elevation Program (public domain).
- Inventory heights: Wellington City Council (CC BY 3.0 NZ), Christchurch City Council (CC BY 4.0), London Borough
  of Camden (Open Government Licence v3.0), Ville de Paris (ODbL), Métropole de Lyon and Bordeaux Métropole
  (Licence Ouverte 2.0). The Amsterdam and Los Angeles County tables carry no inventory heights.

Original tree inventories, canopy height tiles, ALS tiles, building footprints and street-level images are not
redistributed; they remain governed by their providers' terms. Street-level images are referenced by their Mapillary
image keys and are available from Mapillary under CC BY-SA 4.0. Users should acknowledge the sources listed in
`docs/data_provenance.md`.
