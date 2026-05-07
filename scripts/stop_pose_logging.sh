#!/bin/bash

if [ ! -f runs/latest_run.txt ]; then
    echo "No latest run found."
    exit 1
fi

RUN_ID=$(cat runs/latest_run.txt)
RUN_DIR="runs/${RUN_ID}"

for PID_FILE in "${RUN_DIR}"/logs/*_pose_logger.pid; do
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        kill "$PID" 2>/dev/null
        rm "$PID_FILE"
    fi
done

echo "Pose logging stopped."

echo "Saved files:"
ls -lh "${RUN_DIR}/pose_csv"
