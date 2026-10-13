# Source raster note

These are the same corrected source rasters copied into `models/serf_gazebo/source_rasters/`
(see the `NOTE.md` there and `../../serf_gazebo/README.md` for the full build/fix writeup),
archived here as well under their original versioned filenames because they are the direct
inputs to `serf_gazebo_v2`, `serf_gazebo_v3`, and the DEM/DTM canopy + object-detection analysis
behind `worlds/serf_trees.sdf` / `worlds/serf_trees_v2.sdf`:

- `SERF_Gazebo_RGB_v3.tif` — orthophoto, diffuse/normal texture source.
- `SERF_Gazebo_DEM_v4.tif` — digital elevation model (surface incl. canopy); visual heightmap
  source for `serf_gazebo`, `serf_gazebo_v2`, `serf_gazebo_v3`.
- `SERF_Gazebo_DTM_v4.tif` — digital terrain model (bare-earth), validated artifact-free;
  collision heightmap source for `serf_gazebo_v2`/`serf_gazebo_v3` and canopy-height analysis.
- `SERF_Gazebo_DTM_v2.tif` — earlier draft bare-earth DTM (superseded by `_v4` for
  collision/canopy use, kept here since it is what's archived as `serf_gazebo/source_rasters/
  SERF_Gazebo_DTM.tif`).

Filenames keep their `_v3`/`_v4` version suffixes here (unlike `serf_gazebo/source_rasters/`,
which renames to stable filenames) since this directory intentionally holds inputs for multiple
derived models/analyses that reference specific raster versions.
