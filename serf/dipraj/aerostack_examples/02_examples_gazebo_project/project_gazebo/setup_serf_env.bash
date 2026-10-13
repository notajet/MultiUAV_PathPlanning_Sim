#!/usr/bin/env bash
set -e

# Run from project_gazebo folder (matches ROS2_MultiUAV_3D's setup_antarctica_env.bash
# convention/naming). AS2's launch_simulation.py resolves world_name by appending
# "<world_name>.sdf" directly onto each GZ_SIM_RESOURCE_PATH entry - confirmed by the
# actual resolution error hit when this was missing:
#   "neither fireweed_serf.sdf and fireweed_serf.sdf.jinja not found in [...]"
#
# UNLIKE Antarctica: this repo keeps models/ and worlds/ at the REPO ROOT (same
# convention already used by every other SERF model here - serf_gazebo, serf_gazebo_v2,
# serf_gazebo_v3, serf_gazebo_world, worlds/serf_trees.sdf), not nested inside
# project_gazebo/. So this points at the repo root's models/worlds, not THIS_DIR's own
# (which don't exist) - not a copy-paste of Antarctica's script, adapted deliberately.
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${THIS_DIR}/../../.." && pwd)"

export GZ_SIM_RESOURCE_PATH="${REPO_ROOT}/models:${REPO_ROOT}/worlds${GZ_SIM_RESOURCE_PATH:+:${GZ_SIM_RESOURCE_PATH}}"
export IGN_GAZEBO_RESOURCE_PATH="${REPO_ROOT}/models:${REPO_ROOT}/worlds${IGN_GAZEBO_RESOURCE_PATH:+:${IGN_GAZEBO_RESOURCE_PATH}}"

echo "GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH"
echo "IGN_GAZEBO_RESOURCE_PATH=$IGN_GAZEBO_RESOURCE_PATH"

# Dashboard: prefer the original working SERF assets
REPO_ROOT="/home/ubuntu/Documents/GitHub/MultiUAV_PathPlanning_Sim"
export GZ_SIM_RESOURCE_PATH="$REPO_ROOT/models:$REPO_ROOT/worlds:${GZ_SIM_RESOURCE_PATH:-}"
export IGN_GAZEBO_RESOURCE_PATH="$REPO_ROOT/models:$REPO_ROOT/worlds:${IGN_GAZEBO_RESOURCE_PATH:-}"
