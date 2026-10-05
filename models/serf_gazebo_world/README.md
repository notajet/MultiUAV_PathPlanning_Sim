# serf_gazebo_world

Outdoor UAV flying arena terrain at QUT SERF (Samford site), built from raster assets
provided by Juan Sandino, validated in `uas_gazebo_sim` (`models/fireweed_serf`, branch
`ros2Gazebo`).

## What was taken from Juan's project

Only the three raster files listed in his `INSTALL.md` (too large for his repo's own git
history):

- `maps/serf_dtm_gz_4097.tif` (67 MB) -> archived unmodified as `source_rasters/serf_gazebo_world_dtm_4097_raw.tif`
- `materials/textures/serf_diffuse.png` (141 MB) -> `materials/textures/serf_gazebo_world_diffuse_8192.png`
- `materials/textures/serf_normal.png` (107 MB) -> `materials/textures/serf_gazebo_world_normal_8192.png`

Renamed to this repo's `serf_gazebo_world_*` prefix for consistency with the other SERF
models here. No SDF, model.config, world file, or GUI config was copied from his repo -
`model.sdf` and `model.config` in this directory are written fresh, following this repo's
own `<heightmap>` structure (see `serf_gazebo_v3/model.sdf`), using only the technical
facts needed to place his raster correctly (footprint size, elevation range - see below).

## Bug found + fix: raw GeoTIFF does not render in this repo's gz-sim

The DTM raster is a single-band Float32 GeoTIFF with real elevation values (`gdalinfo
-stats`: Minimum=113.577, Maximum=123.883) but **no embedded CRS/geotransform**. Pointing
`<heightmap><uri>` directly at that raw `.tif` (matching Juan's own `model.sdf` exactly) was
tried first and does not work in this repo's installed gz-sim (8.15.0):

```
[Wrn] [Dem.cc:232] Failed to automatically compute DEM size.
[Dbg] [Dem.cc:408] Unable to obtain the georeferenced values for coordinates (0,0)
```

gz-common's GDAL-backed DEM loader requires an embedded geotransform to sample elevation
values at runtime and silently returns nothing without one. Confirmed visually: the model
entity existed in the scene tree, but nothing rendered - an empty flat grid, no terrain
geometry, no texture. This is a *different* message from the pre-existing, harmless
`SDFFeatures.cc` "heightmap collision not implemented for dartsim" warning that every
heightmap model in this repo logs (collision-only, doesn't affect visuals - see
`serf_gazebo/README.md`); the `Dem.cc` warnings above are specific to this raw-GeoTIFF path
and broke the visual terrain too.

**Fix**: `maps/serf_gazebo_world_dtm_4097.png`, an 8-bit grayscale derivative generated the
same way as every other heightmap in this repo:

```
gdal_translate -ot Byte -scale 113.577 123.883 0 255 -r bilinear \
  source_rasters/serf_gazebo_world_dtm_4097_raw.tif maps/serf_gazebo_world_dtm_4097.png
```

Same 4097x4097 pixel dimensions, only bit depth changes. This uses gz-common's
`ImageHeightmap` loader instead of the `Dem`/GDAL loader, sidestepping the georeferencing
requirement entirely - verified working (no `Dem.cc` warnings, heightfield loads) via a
headless parse check before this fix was applied.

## Single-layer heightmap, not dual-layer

Unlike `serf_gazebo_v2`/`serf_gazebo_v3` (separate DEM-visual / DTM-collision heightmaps),
this bundle ships one bare-earth DTM raster only, used for both collision and visual - same
pattern as `models/Mini3_Antarctica/model.sdf`.

## Vertical convention - now matches our other models, NOT Juan's

Because the fix above switches this model onto our own `ImageHeightmap`/8-bit-PNG pipeline,
this terrain now follows the same convention as `serf_gazebo`/`_v2`/`_v3`: pixel value is
rescaled linearly across `<size>` z (10.306 = 123.883 - 113.577) and offset by `<pos>` z =
0.0, so it renders in a roughly 0-10.3 m world-frame Z range - **not** the real ~113-124 m
absolute elevation described in Juan's `INSTALL.md` for his own environment (ground at his
world origin: 119.478 m). That description does not apply to this model as built here. If
real/absolute elevation placement is ever needed later (e.g. to match a
`spherical_coordinates`-anchored world), `pos.z` would need to be set to 113.577 instead of
0.0 - not done here, since no other model in this repo uses that convention.

## Other values taken from Juan's model.sdf (not re-derived)

`<size>` x/y = 132.0 x 132.0 m: the raster carries no embedded geotransform, so this
real-world footprint cannot be derived from the file itself. Taken directly from his
`model.sdf` (`models/fireweed_serf/model.sdf`, `ros2Gazebo` branch) - the only place this
value is recorded, since his pipeline originally produced this crop.

`use_terrain_paging=true` + `sampling=1` (visual) deliberately matches his `model.sdf` for
this exact raster/texture pair, rather than this repo's usual `use_terrain_paging=false` (see
`serf_gazebo_v3`) - kept even after the format fix above, since his settings are the only
ones actually validated against an 8192x8192 texture at this real size; our own
`use_terrain_paging=false` convention was only validated against our smaller
102.667x89.309 m / 4014 px texture setup.

`serf_gazebo`, `serf_gazebo_v2`, `serf_gazebo_v3` and `worlds/serf_trees*.sdf` are all left
untouched by this model.
