# SERF Gazebo World — Build Process

This document records how the `models/serf_gazebo/` terrain model was built for the QCR Multi-UAV 3D path planning project (WP1, SERF field testing). It follows the team's internal guide, *"Creating Worlds in Gazebo Sim,"* combining ArcGIS Pro raster exports with GDAL/Python processing and validation in Gazebo Sim (Harmonic).

A fuller, supervisor-facing writeup is available in `SERF_Gazebo_World_Build_Process.docx` (project documentation).

## Pipeline overview

Three source rasters, all clipped from the SERF site survey in ArcGIS Pro and projected to `WGS 1984 UTM Zone 56S` (EPSG:32756):

- **Diffuse map** — RGB orthophoto
- **DEM** — elevation data, used to build the terrain heightmap
- **Normal map** — generated from the DEM via `rsmeta-create-normal-map`, aligned to the diffuse map's extent

Assembled into `models/serf_gazebo/` following the reference repo's (`saef-uas/uas_gazebo_sim`) `<heightmap>`-based SDF convention.

## Key steps

1. Clip ROI from source imagery in ArcGIS Pro (`Clean_Boundary` / `Gazebo_ROI_SERF` polygon), export DEM (16-bit unsigned TIFF) and RGB (8-bit TIFF), reproject to EPSG:32756.
2. Validate every raster with `gdalinfo` (CRS, pixel size, dimensions, NoData, min/max) rather than trusting the export dialog.
3. Reclassify DEM boundary-padding pixels to the minimum real terrain value (113 m) instead of using `gdal_fillnodata`, to avoid fabricating unsurveyed terrain.
4. Generate the normal map from the corrected DEM, targeting the diffuse map's extent.
5. Convert the DEM to an 8-bit grayscale heightmap PNG via `gdal_translate` (bilinear resampling, to avoid cubic-resampling ringing at the pad/terrain boundary).
6. Assemble `model.config` / `model.sdf`, test headless (`gz sim -s -r`) then visually (`gz sim -r`).

## Problems found and fixed

| Issue | Root cause | Fix |
|---|---|---|
| Exported PNGs unusable as DEM source | ArcGIS preview thumbnails mistaken for real elevation data | Switched to validated GeoTIFF exports |
| DEM in geographic WGS84, not UTM | Export CRS left as geographic | Re-exported via Project Raster → EPSG:32756 |
| DTM exported as 100% zero / 2×2 raster | Oversized Cell Size left in ArcGIS Environments from a prior run | Reset Environments, re-verified source before clipping |
| 45.79% of DEM pixels = 0 at boundary | ArcGIS clip padding outside the true capture area | Reclassified to minimum real terrain value (113 m), not `gdal_fillnodata` |
| Gazebo: "Unsupported image format" on heightmap load | `gz-common`'s loader only accepts 8-bit grayscale PNG | Regenerated heightmap as 8-bit |
| Gazebo GUI crash (Ogre2 Terra shadow-mapper assertion) | `gz-rendering` 8.2.3 heightmap-size-dependent bug (confirmed via a 4-test GPU/shadow matrix; 8193px always crashed, 4097px always clean) | Reduced heightmap to 4097×4097 |
| **Diffuse texture torn/streaked, stretched down cliff faces** | **DEM and RGB were clipped with an inverted (Outside instead of Inside) ArcGIS clip type — their real data covered almost entirely non-overlapping ground (0.005% overlap, confirmed pixel-by-pixel)** | **Re-clipped DEM with the correct clip type against the same boundary as the RGB; verified 99.98% overlap after the fix** |

**Note for the team:** the internal PDF guide's instruction to select *"Outside Clipping Type"* during raster export (Section 3.2, step 3) appears to be an error and was the root cause of the most significant issue above. Worth correcting in the guide to avoid this recurring on future site datasets.

## Current state

- Committed on `feature/gazebo-world-samford`, visually verified in the Gazebo GUI (correct terrain relief, correctly draped texture, no misalignment)
- Source rasters (RGB, DEM, DTM) archived in `models/serf_gazebo/source_rasters/` via Git LFS
- Heightmap held at 4097×4097 due to the confirmed rendering crash at 8193×8193

## Known limitations / next steps

- **No physics collision yet** — no installed `gz-physics` engine (dartsim, bullet-featherstone, TPE, classic bullet) supports heightmap collision in this build. Terrain is visual-only; needs a mesh-based collision shape or an upstream engine update before drone landing/collision testing.
- **DTM** — a draft bare-earth DTM was generated (ArcGIS Focal Statistics, minimum filter, empirically sized to site canopy scale) and validated as artifact-free, but not yet integrated. Pending confirmation from supervisors on whether/why it's required.
- **Real obstacle integration** — replacing QuickNav's synthetic obstacles with real, georeferenced SERF obstacles remains a WP2 follow-up.

## Reference

- Team guide: *"Creating Worlds in Gazebo Sim"* (internal PDF)
- Reference model structure: `saef-uas/uas_gazebo_sim` (`worlds/serf/serf.sdf`, `models/flying_arena_serf/`)
