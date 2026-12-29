# Method

## Co-registration

- One displacement for each image date of a city. Image dates come from the polygons of the metadata of CHM v2.
- Windows of 512 x 512 pixels, at least three for each date. Windows can be placed around known trees or on a regular grid.
- For shifts of up to 24 pixels, the normalized cross-correlation of the map (heights limited to 25 m) with the building footprints of
  negative sign, for windows with a building share of 2 to 90%, and of the map averaged over 13 x 13 pixels with the 90th percentile of NDVI.
- The surfaces of all windows of a date are averaged. The position of the maximum, refined with a parabola, minus the constant offset of
  the layer is the estimate of the layer. The displacement is the mean of the two estimates. Where they differ by more than 8 m, the map
  keeps its released position.
- The constant offsets are medians of the differences from reference height data, counted to the east and toward the pole
  (`model.json`, `coregistration`). The reference is laser scanning and, in Würzburg, a surface model from aerial images.

## Additive fusion

- `log(p / (1 - p)) = intercept + f1(x1) + ... + f10(x10)`. Each function is a cubic B-spline with six knots at quantiles of the input,
  constant outside their range. The standardized basis functions have an L2 penalty of 10.
- Training positions: trees of at least 8 m from public inventories, and empty positions along the same streets, at least 12 m from any
  inventoried tree and at most one per map pixel and city. Trees are not reduced to one per pixel. All cities and both classes have equal weight.
- A position is mapped as a tree when `p` exceeds 0.355, the threshold with the largest mean Youden index on labels checked with laser scanning.
- Tree height comes from an additive ridge regression on laser scanning heights with the same inputs, rescaled to the variance of the
  reference heights.
- Every city is predicted by models fitted without it. The coefficients in `model.json` are fitted to all cities.
