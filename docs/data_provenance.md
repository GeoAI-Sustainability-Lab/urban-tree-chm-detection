# Data provenance

| Source | Provider | Licence | Use |
| --- | --- | --- | --- |
| CHM v1 | Meta and World Resources Institute, High Resolution Canopy Height Maps (registry.opendata.aws/dataforgood-fb-forests) | CC BY 4.0 | Window maxima, acquisition dates |
| CHM v2 | Meta and World Resources Institute, Version 2 High Resolution Canopy Height Maps (registry.opendata.aws/dataforgood-fb-forestsv2) | CC BY 4.0 | Window maxima, acquisition dates |
| Building footprints | Overture Maps Foundation, buildings theme 2026-09-23.1 | ODbL 1.0 | Building distance, sun-side and anti-solar flags |
| ALS, Wellington and Christchurch | Land Information New Zealand, 1 m DSM and DEM | CC BY 4.0 | Presence check, ALS height |
| ALS, Camden | Environment Agency, National LIDAR Programme, 1 m first-return DSM and DTM | Open Government Licence v3.0 | Presence check, ALS height |
| ALS, Amsterdam | AHN4 via PDOK, 0.5 m DSM and DTM | CC0 1.0 | Presence check, ALS height |
| ALS, Paris, Lyon, Bordeaux | IGN LiDAR HD, 0.5 m height above ground | Licence Ouverte 2.0 | Presence check, ALS height |
| ALS, Los Angeles County | USGS 3D Elevation Program, 2016, height above ground 2 m | Public domain | Presence check, ALS height |
| Street-level images | Mapillary contributors | CC BY-SA 4.0 | Presence check (image keys only) |
| Tree inventories | 25 city governments (open data portals) | Per city, see `data_provenance_inventories.md` | Tree positions, heights, crowns, species |

Acquisition windows of the ALS products were taken from the LINZ collection temporal extent, the survey dates in
the Environment Agency tile file names, the GPS time of the AHN4 point clouds and the IGN tile metadata
(`data/als/acquisitions.json`).
