#!/bin/bash

# Usage:
# ./scripts/create_run_folder.sh wind_1ms
# ./scripts/create_run_folder.sh baseline

RUN_NAME=$1

if [ -z "$RUN_NAME" ]; then
    echo "Usage: ./scripts/create_run_folder.sh <run_name>"
    exit 1
fi

RUN_ID="${RUN_NAME}_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="runs/${RUN_ID}"

mkdir -p "${RUN_DIR}/logs"
mkdir -p "${RUN_DIR}/config"
mkdir -p "${RUN_DIR}/pose_csv"
mkdir -p "${RUN_DIR}/results_csv"

# Copy useful config files if they exist
cp aerostack_examples/02_examples_gazebo_project/project_gazebo/config/world_swarm.yaml \
    "${RUN_DIR}/config/" 2>/dev/null

cp aerostack_examples/02_examples_gazebo_project/project_gazebo/config/world_swarm_wind.yaml \
    "${RUN_DIR}/config/" 2>/dev/null

cp worlds/empty_wind.sdf \
    "${RUN_DIR}/config/" 2>/dev/null

echo "${RUN_ID}" > runs/latest_run.txt

echo "Created run folder:"
echo "${RUN_DIR}"
