# serf_gazebo_v3

Variant of `serf_gazebo_v2`, built to host the discrete tree/shrub models placed in
`worlds/serf_trees.sdf`.

## Why this exists

`serf_gazebo_v2`'s visual heightmap is derived from DEM_v4, which already encodes real
canopy bumps everywhere trees exist on site - including the 8 locations where
`worlds/serf_trees.sdf` places discrete `tree_oak_fuel` / `shrub_primitive` models to
represent those same trees. Checking terrain height vs. each tree model's own height at
its location confirmed the terrain surface sat 2-14 m *above* the top of the tree mesh at
all 8 spots - the discrete trees would render fully buried inside the terrain, invisible.

## What's different from serf_gazebo_v2

- **Visual heightmap**: DEM_v4 with those same 8 footprints blended down to DTM_v4
  (bare-earth) - a full flatten within each footprint's measured canopy radius, cosine-
  feathered back to the original DEM over an additional 40% margin so there's no visible
  seam. Everywhere else (all other real canopy on site, not modeled as a discrete tree)
  is byte-for-byte identical to `serf_gazebo_v2`.
- **Collision heightmap**: unchanged - same DTM_v4 file as `serf_gazebo_v2`. It was always
  bare-earth, so it never had this problem.
- **Textures**: unchanged from `serf_gazebo_v2`/`serf_gazebo`.

`serf_gazebo` and `serf_gazebo_v2` are both left untouched by this model.

See `model.sdf` in this directory for the full technical writeup (flattening method, the
DTM-flatness sanity check performed first, and the shared vertical-anchor convention
carried over from `serf_gazebo_v2`).
