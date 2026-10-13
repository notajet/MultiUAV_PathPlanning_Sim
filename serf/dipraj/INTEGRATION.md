# MultiUAV_PathPlanning_Sim — SERF integration

This patch continues Taj's existing repository and Tkinter dashboard. It replaces the earlier instruction to move into Dipraj's repository.

## Install

Extract this ZIP into Downloads, then run:

```bash
python3 ~/Downloads/MultiUAV_SERF_Integration/install.py \
  ~/Documents/GitHub/MultiUAV_PathPlanning_Sim \
  --terrain-repo ~/Documents/GitHub/QCR_Multi-UAV_3D-SERF_Gazebo_ROS2
cd ~/Documents/GitHub/MultiUAV_PathPlanning_Sim
bash scripts/run_serf_dashboard.sh
```

Existing files replaced by the installer are backed up under `serf/integration_backups/`. The original root planner, QuickNav files, Aerostack example, `serf/targets.kml`, and `serf/generated` mission remain in place. The dashboard is updated from our V9 work, retaining its map, telemetry, separation and process controls.

## Imported components and ownership

`serf/dipraj/` contains selected, attributed source from the supplied QCR_Multi-UAV_3D-SERF_DECKGA_QuickNav_Gazebo ZIP: the CLI planner and its dependencies, QuickNav pipeline, SERF executor and CSV logging, RViz markers, demo inputs, fireweed terrain, and the required Aerostack project launch/configuration files. Unrelated worlds, datasets and experiments are excluded. Imported source files are unchanged; UPSTREAM_MANIFEST.json records their SHA-256 checksums. The upstream GPL-3.0 LICENSE and Aerostack AUTHORS/LICENSE are retained. The dashboard integration, installer and adapter are additions to this project; the imported algorithms and executor should be credited to their upstream authors in the report.

The ZIP omits the two terrain textures. Installation supplies them from the existing QCR terrain checkout. Its `serf_gazebo_world/README.md` documents these as renamed versions of Juan Sandino's original `serf_diffuse.png` and `serf_normal.png`. No unrelated 103 m aerial image is substituted for the 132 m terrain.

## First run

1. **Plan routes** reconstructs the demo inputs and runs the imported DECK-GA / QuickNav pipeline inside `serf/dipraj`.
2. **Setup → Load SERF setup and aerial map** loads the 132 m terrain and the resulting routes.
3. Start **Gazebo**, then **Aerostack2**. The latter uses `-s` to avoid starting a second simulator.
4. **Check mission** performs the executor dry run. Then connect ROS and inspect the three poses before **Run + record**.
5. Results are written under `serf/dipraj/results_csv_serf_demo`; use **Analyse run** to read the latest summary.

The default uses the existing Humble environment and Ogre. If installed, select Dipraj's workspace explicitly:

```bash
bash scripts/run_serf_dashboard.sh ~/as2_harmonic_ws/install/setup.bash ogre2
```

Changing the renderer does not install or change Gazebo versions. Python dependencies are NumPy, SciPy, matplotlib, Pillow, PyYAML and tkinter, plus the existing ROS/Aerostack2, tmux and tmuxinator installation.

## Current scope

This is the imported **demo** workflow: 50 screenshot-derived points and 13 obstacle boxes, not the supervisor's KML mission and not OctoMap. Terrain is around world Z=120 m; those coordinates do not mean 120 m above ground. The agreed 15–20 m terrain clearance and surveyed KML registration still need integration. The old local-Z=15 mission is preserved but must not be loaded into this world without conversion.

Preview retains the executor's offset/clamping convention. Neither preview nor a successful dry run proves collision clearance. Stop processes is process management, not a landing command; detached tmux sessions can remain.

Validation here covers Python/shell syntax, selected source integrity, installation and texture resolution, and demo-input reconstruction. ROS/Gazebo flight and rendering require testing on Ubuntu; no successful flight is claimed by this patch.
