# Changelog

## 1.0.1 (2026-12-16)

- Image case a (crown size, Lyon; Fig. 8a of the manuscript): every tree of the window must have an inventory planting year
  before the acquisition year, and the city-wide rates of the case are computed over the trees that meet the same
  conditions (`analysis/verify/verify_27_cases.py`, fact `S28.cases`). The window of 1.0.0 held trees planted after the
  2019 image. The new window has 25 trees planted 2007–2017; the base image of the Lyon panel is BD ORTHO 2020
  (`analysis/figures/ortho_tiles.py`, `analysis/figures/figs6_cases.py`, `register/figure_values/FigCS_values.json`).
- Supplementary tables follow the revised supplementary material: the new Table S1 lists the rules and parameters not given in
  the main text, and the former Tables S1–S6 are Tables S2–S7; Table S5 adds four checks (fixed ground width of 5 m, window
  maximum at least half of the inventory height, time between street-level image and CHM acquisition, trunk intersection in
  the 360° panoramas of Taipei) (`tables/supplementary/`, `tables/README.md`).

## 1.0.0 (2026-12-16)

First public release.

- Register of verified results with 88 facts from 35 stages (0 to 34), and the values behind the nine main figures, the five
  supplementary figures and the graphical abstract.
- Derived tables: Data S1 (Tables D1–D9) and the supplementary Tables S1–S6, as CSV.
- Tree-level ALS tables for nine surveys at eight sites, image keys and labels of the street-level presence check,
  and per-city parameters of the crown-diameter detection function, with the reproduction scripts, the frozen
  numerical contract and the tests.
- Analysis scripts as run: verification chain, rebuild of the tree-level tables with Overture Maps buildings,
  sampling of between-tree midpoints and window shifts, crown-diameter tables and figure scripts.
