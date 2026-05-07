#!/bin/bash

# Records drone pose topics to CSV files in the latest run folder.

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

ros2 topic echo /drone0/self_localization/pose --csv > "${RUN_DIR}/pose_csv/drone0_pose.csv" &
echo $! > "${RUN_DIR}/logs/drone0_pose_logger.pid"

ros2 topic echo /drone1/self_localization/pose --csv > "${RUN_DIR}/pose_csv/drone1_pose.csv" &
echo $! > "${RUN_DIR}/logs/drone1_pose_logger.pid"

ros2 topic echo /drone2/self_localization/pose --csv > "${RUN_DIR}/pose_csv/drone2_pose.csv" &
echo $! > "${RUN_DIR}/logs/drone2_pose_logger.pid"

echo "Pose logging started."
echo "Run this after the mission finishes:"
echo "./scripts/stop_pose_logging.sh"
