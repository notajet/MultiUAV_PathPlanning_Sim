#!/usr/bin/env bash
set -e
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TERRAIN_ROOT="$(realpath "${1:?Usage: bash scripts/run_serf_gui.sh /path/to/QCR_Multi-UAV_3D-SERF_Gazebo_ROS2}")"
source /opt/ros/humble/setup.bash
source /opt/ros/humble/share/aerostack2/local_setup.bash
export SERF_TERRAIN_REPO="$TERRAIN_ROOT"
export SERF_PROFILE=1
export UAV_PROJECT_DIR="$PROJECT_ROOT"
export AS2_SIMULATION_CONFIG="$PROJECT_ROOT/serf/generated/world_serf.yaml"
export IGN_GAZEBO_RESOURCE_PATH="$PROJECT_ROOT/serf/generated:$TERRAIN_ROOT/models:${IGN_GAZEBO_RESOURCE_PATH:-}"
export GZ_SIM_RESOURCE_PATH="$PROJECT_ROOT/serf/generated:$TERRAIN_ROOT/models:${GZ_SIM_RESOURCE_PATH:-}"
test -f "$AS2_SIMULATION_CONFIG" || { echo 'Run prepare_serf.py first'; exit 1; }
cd "$PROJECT_ROOT"
exec python3 -X faulthandler multi_uav_control_dashboard_tk.py
