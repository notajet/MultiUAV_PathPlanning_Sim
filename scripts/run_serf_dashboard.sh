#!/usr/bin/env bash
set -e
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export SERF_AS2_SETUP="${1:-${SERF_AS2_SETUP:-/opt/ros/humble/share/aerostack2/local_setup.bash}}"
export SERF_RENDERER="${2:-${SERF_RENDERER:-ogre}}"
source /opt/ros/humble/setup.bash
source "$SERF_AS2_SETUP"
source "$ROOT/serf/dipraj/aerostack_examples/02_examples_gazebo_project/project_gazebo/setup_serf_env.bash"
export UAV_PROJECT_DIR="$ROOT"
cd "$ROOT"
exec python3 -X faulthandler multi_uav_control_dashboard_tk.py
