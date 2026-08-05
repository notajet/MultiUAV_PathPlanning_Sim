#!/bin/bash

# Records drone pose topics to CSV files in the latest run folder.
# Waits for pose topics to become available before starting each logger.
# Should be run before the mission starts, and stopped after the mission finishes.

if [ ! -f runs/latest_run.txt ]; then
    echo "No latest run found. Create one first:"
    echo "./scripts/create_run_folder.sh wind_1ms"
    exit 1
fi

RUN_ID=$(cat runs/latest_run.txt)
RUN_DIR="runs/${RUN_ID}"

mkdir -p "${RUN_DIR}/pose_csv"
mkdir -p "${RUN_DIR}/logs"

echo "Recording pose data to ${RUN_DIR}/pose_csv"

for DRONE in drone0 drone1 drone2; do
    TOPIC="/${DRONE}/self_localization/pose"

    echo "Waiting for ${TOPIC}..."

    until ros2 topic info "${TOPIC}" >/dev/null 2>&1; do
        sleep 1
    done

    echo "Starting logger for ${TOPIC}"

    ros2 topic echo "${TOPIC}" --csv > "${RUN_DIR}/pose_csv/${DRONE}_pose.csv" &
    echo $! > "${RUN_DIR}/logs/${DRONE}_pose_logger.pid"
done

echo "Pose logging started."
echo "Run this after the mission finishes:"
echo "./scripts/stop_pose_logging.sh"
