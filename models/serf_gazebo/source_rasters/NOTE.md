# Source raster note

On 2026-09-03, these three archived source rasters were replaced with corrected exports:

- `SERF_Gazebo_RGB.tif` (was `SERF_Gazebo_RGB_v3.tif`)
- `SERF_Gazebo_DEM.tif` (was `SERF_Gazebo_DEM_v4.tif`)
- `SERF_Gazebo_DTM.tif` (was `SERF_Gazebo_DTM_v2.tif`)

The originals were exported from ArcGIS Pro with an inverted ("Outside" instead of "Inside") clip type, causing the DEM's real elevation data and the RGB orthophoto's real photo data to cover almost entirely non-overlapping ground (~0.005% overlap). The DEM was re-clipped with the correct clip type against the same boundary as the RGB; verified 99.98% overlap after the fix. See `../README.md` for the full build process and problem/fix writeup.

The DTM here is a draft bare-earth approximation (ArcGIS Focal Statistics, minimum filter, 13x13 window) — validated as artifact-free but not yet integrated into `model.sdf`, pending supervisor confirmation on whether it's required.

Filenames are kept stable (no `_v3`/`_v4` suffix) since these represent the current source rasters for this model, not a version history.
