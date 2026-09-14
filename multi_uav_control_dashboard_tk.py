#!/usr/bin/env python3

"""
Taj Foley
Multi-UAV Simulation Control Dashboard - Tkinter version V8.1
EGH490 Multi-UAV Path Planning

Run:
    cd ~/Documents/GitHub/MultiUAV_PathPlanning_Sim
    source /opt/ros/humble/setup.bash
    source /opt/ros/humble/share/aerostack2/local_setup.bash
    python3 multi_uav_control_dashboard_tk.py

V8 GCS:
    Connect ROS after starting the simulator/stack. Topic settings can be
    changed to match `ros2 topic list -t`; reconnect after editing.
    Pose: geometry_msgs/PoseStamped; speed: geometry_msgs/TwistStamped;
    battery: sensor_msgs/BatteryState; GPS: sensor_msgs/NavSatFix.
    Missing data displays as unavailable; samples expire after two seconds
    without reception. Last-known map positions remain marked with their age. No ROS installation is needed to open the GUI.
    The attitude display uses ROS quaternion orientation (yaw about +Z).
    Map +X points right; +Y points up. Frame Z is not necessarily AGL altitude.

    Optional background images require Pillow: sudo apt install python3-pil.imagetk
    Load an axis-aligned image and enter its local-coordinate edge bounds
    and ROS frame. This is manual calibration, not geographic georeferencing.

    Load routes accepts JSON, for example:
    {"frame_id":"earth","routes":{"drone0":[[0,0,2],[10,5,2]],
                                 "drone1":[[0,10,3],[10,15,3]]}}
    Load mission routes can read plain-data/NumPy pickles containing explicit
    coordinate routes under routes/paths. Other schemas need a planner adapter.
    External JSON previews are labelled separately from mission-linked routes.

    RTK fix type is not inferred from NavSatFix. No QGC window is embedded.
    Separation is a monitoring display, not an avoidance controller.
    Original simulation commands and process controls are retained.
    V8.1 adds expandable Workflow, Vehicle details, Fleet telemetry and
    Separation sections, initially collapsed to give the map more room.
    Mission summary, connection controls and events remain visible.
    V8 adds adjustable map/table panes, workflow status, linked selection,
    pan/zoom/follow, a mission summary, and an event strip.
    Readiness: Gazebo uses changing /clock samples; stack uses fresh poses.
    An executor exiting with code 0 is not a verified flight-completion signal.
    Logging "Recording" requires CSV changes and a live separation-monitor PID;
    this is a liveness indication, not validation of the recorded file contents.
    Setup's namespaces drive telemetry and separation-monitor arguments.
    Gazebo vehicle creation and pose logger namespace support remain owned by
    world_swarm.yaml and your existing project scripts; they must match Setup.
    Unwired wind/payload/noise controls are removed, not silently applied.
    Export requirements.txt runs pip freeze in this interpreter on your machine.
    Install ROS, Tkinter and other system packages separately via apt/rosdep.
    Route JSON is a preview only; the existing mission executor still takes .pkl.
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Dict, Optional


APP_TITLE = "Multi-UAV Ground Control V8"

# Both the first two classes are pretty much just pure thread management,
# purely to avoid blocking the Tkinter main thread.
# The Dashboard class is where the UI and logic are implemented.


@dataclass
class ManagedProcess:
    """
    Represents a managed subprocess with its name, command, and process handle.
    """

    name: str
    command: str
    process: subprocess.Popen


class ProcessManager:
    """
    Manages a collection of subprocesses, providing methods to start,
    stop, and check their status.
    """

    def __init__(self, log_callback):
        self.processes: Dict[str, ManagedProcess] = {}
        self.log = log_callback

    def is_running(self, name: str) -> bool:
        managed = self.processes.get(name)
        return bool(managed and managed.process.poll() is None)

    def start(
        self,
        name: str,
        command: str,
        cwd: Optional[str] = None
    ) -> None:
        """
        Start a subprocess with the given command and working directory.
        If a process with the same name is already running, it will not
        start a new one.
        """

        if self.is_running(name):
            self.log(name, f"Already running: {name}")
            return

        self.log(name, f"$ {command}")

        try:
            process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=cwd if cwd and Path(cwd).exists() else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

        except Exception as exc:
            self.log(name, f"Failed to start process: {exc}")
            return

        self.processes[name] = ManagedProcess(
            name,
            command,
            process
        )

        threading.Thread(
            target=self._stream_output,
            args=(name, process),
            daemon=True
        ).start()

    def _stream_output(
        self,
        name: str,
        process: subprocess.Popen
    ) -> None:
        """
        Stream the output of the subprocess to the log callback.
        This runs in a separate thread to avoid blocking the main thread.
        """

        try:
            assert process.stdout is not None

            for line in process.stdout:
                self.log(name, line.rstrip())

        except Exception as exc:
            self.log(name, f"Output stream error: {exc}")

        code = process.poll()

        if code is None:
            code = process.wait()

        self.log(name, f"Process exited with code {code}")

    def stop(self, name: str) -> None:
        """
        Stop the subprocess with the given name, if it is running.
        It first sends SIGINT, then SIGTERM, and finally SIGKILL if the
        process does not terminate.
        """

        managed = self.processes.get(name)

        if not managed or managed.process.poll() is not None:
            self.log(name, f"Not running: {name}")
            return

        self.log(name, f"Stopping {name}...")

        try:
            os.killpg(
                os.getpgid(managed.process.pid),
                signal.SIGINT
            )

            try:
                managed.process.wait(timeout=8)

            except subprocess.TimeoutExpired:
                self.log(
                    name,
                    "SIGINT timeout. Sending SIGTERM..."
                )

                os.killpg(
                    os.getpgid(managed.process.pid),
                    signal.SIGTERM
                )

                try:
                    managed.process.wait(timeout=5)

                except subprocess.TimeoutExpired:
                    self.log(
                        name,
                        "SIGTERM timeout. Sending SIGKILL..."
                    )

                    os.killpg(
                        os.getpgid(managed.process.pid),
                        signal.SIGKILL
                    )

        except Exception as exc:
            self.log(name, f"Failed to stop process: {exc}")

    def stop_all(self) -> None:
        """
        Stop all running subprocesses managed by this ProcessManager.
        """

        for name in list(self.processes.keys()):
            self.stop(name)


class Dashboard(tk.Tk):
    """
    Main application class for the Multi-UAV Simulation Control Dashboard.
    It sets up the user interface, manages subprocesses, and handles
    user interactions.
    """

    def __init__(self):
        """
        Initialize the main dashboard window, set up variables,
        and build the user interface.
        """

        super().__init__()

        self.title(APP_TITLE)
        self.geometry("1320x860")

        default_project = (
            Path.home()
            / "Documents/GitHub/MultiUAV_PathPlanning_Sim"
        )

        self.project_dir_var = tk.StringVar(
            value=str(default_project)
        )

        self.mission_file_var = tk.StringVar(
            value=str(
                default_project
                / "deckga_quicknav_output.pkl"
            )
        )

        self.run_id_var = tk.StringVar(
            value=datetime.now().strftime(
                "baseline_%Y%m%d_%H%M%S"
            )
        )

        self.run_label_var = tk.StringVar(
            value="baseline"
        )

        self.first_wp_wait_var = tk.DoubleVar(
            value=4.0
        )

        self.num_uavs_var = tk.IntVar(
            value=3
        )

        self.wind_speed_var = tk.DoubleVar(
            value=0.0
        )

        self.payload_mass_var = tk.DoubleVar(
            value=1.5
        )

        self.waypoint_noise_var = tk.DoubleVar(
            value=0.0
        )

        # Separation monitoring parameters
        self.separation_warning_var = tk.DoubleVar(
            value=5.0
        )

        self.separation_critical_var = tk.DoubleVar(
            value=3.0
        )

        # Worker threads must never call Tkinter directly.
        # Process output is queued here and consumed by the Tk main thread.
        self.log_queue: queue.Queue[
            tuple[str, str]
        ] = queue.Queue()

        self._closing = False

        self.process_manager = ProcessManager(
            self.enqueue_log
        )

        self.command_widgets: Dict[
            str,
            tk.Text
        ] = {}

        self._build_ui()

        self.after(
            50,
            self.process_log_queue
        )

        self.after(
            1000,
            self.update_status
        )

        self.protocol(
            "WM_DELETE_WINDOW",
            self.on_close
        )

    def _build_ui(self):
        """
        Build the main user interface with tabs for Control,
        Commands, and Logs.
        """

        notebook = ttk.Notebook(self)
        notebook.pack(
            fill="both",
            expand=True
        )

        notebook.add(
            self._build_control_tab(notebook),
            text="Control"
        )

        notebook.add(
            self._build_commands_tab(notebook),
            text="Commands"
        )

        notebook.add(
            self._build_logs_tab(notebook),
            text="Logs"
        )

        bottom = ttk.Frame(self)

        bottom.pack(
            fill="x",
            padx=8,
            pady=6
        )

        self.status_var = tk.StringVar(
            value="Ready"
        )

        ttk.Label(
            bottom,
            textvariable=self.status_var
        ).pack(
            side="left",
            fill="x",
            expand=True
        )

        ttk.Button(
            bottom,
            text="Stop All",
            command=self.process_manager.stop_all
        ).pack(
            side="right",
            padx=4
        )

    def _build_control_tab(self, parent):
        """
        Build the Control tab with project setup,
        simulation parameters, and workflow buttons.
        """

        frame = ttk.Frame(
            parent,
            padding=10
        )

        setup = ttk.LabelFrame(
            frame,
            text="Project / Run Setup",
            padding=10
        )

        setup.pack(
            fill="x",
            pady=6
        )

        self._entry_row(
            setup,
            "Project directory",
            self.project_dir_var,
            self.browse_project_dir,
            0
        )

        self._entry_row(
            setup,
            "Mission .pkl file",
            self.mission_file_var,
            self.browse_mission_file,
            1
        )

        ttk.Label(
            setup,
            text="Run ID"
        ).grid(
            row=2,
            column=0,
            sticky="w",
            pady=4
        )

        ttk.Entry(
            setup,
            textvariable=self.run_id_var
        ).grid(
            row=2,
            column=1,
            sticky="ew",
            padx=4
        )

        ttk.Button(
            setup,
            text="New Run ID",
            command=self.new_run_id
        ).grid(
            row=2,
            column=2,
            padx=4
        )

        ttk.Label(
            setup,
            text="Run label"
        ).grid(
            row=3,
            column=0,
            sticky="w",
            pady=4
        )

        ttk.Entry(
            setup,
            textvariable=self.run_label_var
        ).grid(
            row=3,
            column=1,
            sticky="ew",
            padx=4
        )

        setup.columnconfigure(
            1,
            weight=1
        )

        constraints = ttk.LabelFrame(
            frame,
            text="Simulation Parameters / Constraint Inputs",
            padding=10
        )

        constraints.pack(
            fill="x",
            pady=6
        )

        self._spin_row(
            constraints,
            "No. UAVs",
            self.num_uavs_var,
            1,
            20,
            0,
            0
        )

        self._spin_row(
            constraints,
            "Wind speed (m/s)",
            self.wind_speed_var,
            0,
            50,
            0,
            2,
            increment=0.1
        )

        self._spin_row(
            constraints,
            "Payload mass (kg)",
            self.payload_mass_var,
            0,
            20,
            1,
            0,
            increment=0.1
        )

        self._spin_row(
            constraints,
            "Waypoint noise (m)",
            self.waypoint_noise_var,
            0,
            100,
            1,
            2,
            increment=0.1
        )

        self._spin_row(
            constraints,
            "First waypoint wait (s)",
            self.first_wp_wait_var,
            0,
            60,
            2,
            0,
            increment=0.5
        )

        # Separation monitor inputs
        self._spin_row(
            constraints,
            "Separation warning (m)",
            self.separation_warning_var,
            0,
            100,
            2,
            2,
            increment=0.5
        )

        self._spin_row(
            constraints,
            "Critical separation (m)",
            self.separation_critical_var,
            0,
            100,
            3,
            0,
            increment=0.5
        )

        workflow = ttk.LabelFrame(
            frame,
            text="Run Workflow",
            padding=10
        )

        workflow.pack(
            fill="x",
            pady=6
        )

        buttons = [
            (
                "0. Clean Old Processes",
                "Clean"
            ),
            (
                "1. Start Gazebo Simulation",
                "Gazebo"
            ),
            (
                "2. Start Aerostack2 Stack",
                "Aerostack2"
            ),
            (
                "3. Start Ground Station / RViz2",
                "GroundStation"
            ),
            (
                "4. Run Planner",
                "Planner"
            ),
            (
                "5. Start Pose + Separation Logging",
                "StartLogging"
            ),
            (
                "6. Run Mission",
                "Mission"
            ),
            (
                "7. Stop Pose + Separation Logging",
                "StopLogging"
            ),
            (
                "8. Analyse Run",
                "Analysis"
            ),
        ]

        for idx, (label, name) in enumerate(buttons):

            row = idx // 2
            col = (idx % 2) * 2

            ttk.Button(
                workflow,
                text=label,
                command=lambda n=name: self.start_command(n)
            ).grid(
                row=row,
                column=col,
                sticky="ew",
                padx=4,
                pady=4
            )

            ttk.Button(
                workflow,
                text=f"Stop {name}",
                command=lambda n=name:
                    self.process_manager.stop(n)
            ).grid(
                row=row,
                column=col + 1,
                sticky="ew",
                padx=4,
                pady=4
            )

        for col in range(4):
            workflow.columnconfigure(
                col,
                weight=1
            )

        ttk.Label(
            frame,
            text=(
                "Order: Clean → Gazebo → Aerostack2 → "
                "Ground Station → Planner if needed → "
                "Start Logging → Mission → Stop Logging → "
                "Analyse Run"
            ),
            justify="left",
        ).pack(
            fill="x",
            pady=8
        )

        return frame

    def _build_commands_tab(self, parent):
        """
        Build the Commands tab with a scrollable list
        of editable command text boxes.
        """

        outer = ttk.Frame(
            parent,
            padding=10
        )

        ttk.Label(
            outer,
            text=(
                "Commands are preloaded from the updated "
                "project setup. You do not need to edit "
                "these unless paths change."
            ),
            justify="left",
        ).pack(
            fill="x",
            pady=(0, 8)
        )

        canvas = tk.Canvas(outer)

        scrollbar = ttk.Scrollbar(
            outer,
            orient="vertical",
            command=canvas.yview
        )

        scroll_frame = ttk.Frame(
            canvas
        )

        scroll_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window(
            (0, 0),
            window=scroll_frame,
            anchor="nw"
        )

        canvas.configure(
            yscrollcommand=scrollbar.set
        )

        canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        for name, command in self.default_commands().items():

            group = ttk.LabelFrame(
                scroll_frame,
                text=name,
                padding=6
            )

            group.pack(
                fill="x",
                expand=True,
                pady=6
            )

            text = tk.Text(
                group,
                height=10,
                wrap="none",
                font=("Monospace", 10)
            )

            text.insert(
                "1.0",
                command
            )

            text.pack(
                fill="x",
                expand=True
            )

            self.command_widgets[
                name
            ] = text

        return outer

    def _build_logs_tab(self, parent):
        """
        Build the Logs tab with a scrollable text area
        for displaying logs.
        """

        frame = ttk.Frame(
            parent,
            padding=10
        )

        top = ttk.Frame(
            frame
        )

        top.pack(
            fill="x"
        )

        ttk.Button(
            top,
            text="Clear Log",
            command=self.clear_log
        ).pack(
            side="left",
            padx=4
        )

        ttk.Button(
            top,
            text="Copy Log",
            command=self.copy_log
        ).pack(
            side="left",
            padx=4
        )

        self.log_text = tk.Text(
            frame,
            wrap="none",
            font=("Monospace", 10),
            state="disabled"
        )

        self.log_text.pack(
            fill="both",
            expand=True,
            pady=8
        )

        return frame

    def _entry_row(
        self,
        parent,
        label,
        var,
        browse_cmd,
        row
    ):
        """
        Create a labeled entry row with a browse button.
        """

        ttk.Label(
            parent,
            text=label
        ).grid(
            row=row,
            column=0,
            sticky="w",
            pady=4
        )

        ttk.Entry(
            parent,
            textvariable=var
        ).grid(
            row=row,
            column=1,
            sticky="ew",
            padx=4
        )

        ttk.Button(
            parent,
            text="Browse",
            command=browse_cmd
        ).grid(
            row=row,
            column=2,
            padx=4
        )

    def _spin_row(
        self,
        parent,
        label,
        var,
        low,
        high,
        row,
        col,
        increment=1
    ):
        """
        Create a labeled spinbox row for numeric input.
        """

        ttk.Label(
            parent,
            text=label
        ).grid(
            row=row,
            column=col,
            sticky="w",
            pady=4,
            padx=4
        )

        ttk.Spinbox(
            parent,
            textvariable=var,
            from_=low,
            to=high,
            increment=increment,
            width=12
        ).grid(
            row=row,
            column=col + 1,
            sticky="w",
            pady=4,
            padx=4
        )

    def default_commands(self):
        """
        Returns a dictionary of default commands for each workflow step.
        These commands are preloaded into the Commands tab and can be
        edited by the user.
        """

        return {

            "Clean": "\n".join([
                # The bracketed patterns match the target process names but
                # cannot match this managed shell's own command line.
                "pkill -INT -f '[s]eparation_monitor.py' || true",
                "pkill -INT -f '[i]gn gazebo' || true",
                "pkill -INT -f '[g]zserver' || true",
                "pkill -INT -f '[g]zclient' || true",
                "pkill -INT -f '[p]x4' || true",
                "pkill -INT -f '[r]viz2' || true",
                "pkill -INT -f '[p]arameter_bridge' || true",
                "pkill -INT -f '[r]os_gz_bridge' || true",
                "sleep 3",
                "pkill -TERM -f '[s]eparation_monitor.py' || true",
                "pkill -TERM -f '[i]gn gazebo' || true",
                "pkill -TERM -f '[g]zserver' || true",
                "pkill -TERM -f '[g]zclient' || true",
                "pkill -TERM -f '[p]x4' || true",
                "pkill -TERM -f '[r]viz2' || true",
                "pkill -TERM -f '[p]arameter_bridge' || true",
                "pkill -TERM -f '[r]os_gz_bridge' || true",
                "rm -f /dev/shm/fastrtps_* 2>/dev/null || true",
                "rm -f /dev/shm/sem.fastrtps_* 2>/dev/null || true",
                (
                    "echo 'Old Gazebo, ROS, PX4, RViz, "
                    "separation monitor and Fast DDS "
                    "resources cleaned.'"
                ),
            ]),

            "Gazebo": "\n".join([
                "cd {PROJECT_DIR}",
                "export LIBGL_ALWAYS_SOFTWARE=1",
                "source /opt/ros/humble/setup.bash",
                (
                    "source "
                    "/opt/ros/humble/share/aerostack2/"
                    "local_setup.bash"
                ),
                (
                    "ros2 launch as2_gazebo_assets "
                    "launch_simulation.py \\"
                ),
                (
                    "  simulation_config_file:="
                    "{WORLD_SWARM_FILE}"
                ),
            ]),

            "Aerostack2": "\n".join([
                "source /opt/ros/humble/setup.bash",
                (
                    "source "
                    "/opt/ros/humble/share/aerostack2/"
                    "local_setup.bash"
                ),
                "cd {PROJECT_GAZEBO_DIR}",
                # Aerostack's launcher checks for a terminal. The dashboard
                # captures output through a pipe, so provide a pseudo-terminal.
                (
                    "script -q -e -f -c "
                    "\"./launch_as2.bash -m\" /dev/null"
                ),
            ]),

            "GroundStation": "\n".join([
                "export LIBGL_ALWAYS_SOFTWARE=1",
                "source /opt/ros/humble/setup.bash",
                (
                    "source "
                    "/opt/ros/humble/share/aerostack2/"
                    "local_setup.bash"
                ),
                "cd {PROJECT_GAZEBO_DIR}",
                # Ground-station launcher also requires a terminal.
                (
                    "script -q -e -f -c "
                    "\"./launch_ground_station.bash -m -t -v\" "
                    "/dev/null"
                ),
            ]),

            "Planner": "\n".join([
                "source /opt/ros/humble/setup.bash",
                "cd {PROJECT_DIR}",
                'python3 "DECK_GA & QuickNav.py"',
            ]),

            "StartLogging": "\n".join([
                "source /opt/ros/humble/setup.bash",
                (
                    "source "
                    "/opt/ros/humble/share/aerostack2/"
                    "local_setup.bash"
                ),
                "cd {PROJECT_DIR}",
                "",
                "# Create the run folder",
                "./scripts/create_run_folder.sh {RUN_LABEL}",
                "",
                "# Start existing UAV pose logging",
                "./scripts/start_pose_logging.sh",
                "",
                "# Get the run folder created above",
                "RUN_ID=$(cat runs/latest_run.txt)",
                "",
                "# Build UAV namespaces dynamically",
                'NAMESPACES=""',
                "for ((i=0; i<{NUM_UAVS}; i++)); do",
                '  NAMESPACES="$NAMESPACES drone$i"',
                "done",
                "",
                (
                    'echo "Starting separation monitor '
                    'for:$NAMESPACES"'
                ),
                (
                    'echo "Warning distance: '
                    '{SEPARATION_WARNING} m"'
                ),
                (
                    'echo "Critical distance: '
                    '{SEPARATION_CRITICAL} m"'
                ),
                (
                    'echo "Separation output: '
                    'runs/$RUN_ID"'
                ),
                "",
                "# Start separation monitor in background",
                "python3 scripts/separation_monitor.py \\",
                "  --namespaces $NAMESPACES \\",
                (
                    "  --warning "
                    "{SEPARATION_WARNING} \\"
                ),
                (
                    "  --critical "
                    "{SEPARATION_CRITICAL} \\"
                ),
                '  --output_dir "runs/$RUN_ID" \\',
                (
                    '  > "runs/$RUN_ID/'
                    'separation_monitor.log" 2>&1 &'
                ),
                "",
                "SEPARATION_PID=$!",
                (
                    'echo "$SEPARATION_PID" > '
                    '"runs/$RUN_ID/'
                    'separation_monitor.pid"'
                ),
                "",
                (
                    'echo "Separation monitor PID: '
                    '$SEPARATION_PID"'
                ),
                (
                    'echo "Pose and separation '
                    'logging started."'
                ),
            ]),

            "Mission": "\n".join([
                "source /opt/ros/humble/setup.bash",
                (
                    "source "
                    "/opt/ros/humble/share/aerostack2/"
                    "local_setup.bash"
                ),
                "cd {PROJECT_DIR}",
                (
                    "python3 "
                    "deckga_quicknav_ros2/"
                    "deckga_as2_execute.py \\"
                ),
                (
                    "  --deckga_pkl "
                    "{MISSION_FILE} \\"
                ),
                (
                    "  --first_wp_wait "
                    "{FIRST_WP_WAIT} \\"
                ),
                "  --ensure_reach \\",
                "  --verbose",
            ]),

            "StopLogging": "\n".join([
                "cd {PROJECT_DIR}",
                "",
                "RUN_ID=$(cat runs/latest_run.txt)",
                "",
                "# Stop separation monitor",
                (
                    'if [ -f '
                    '"runs/$RUN_ID/'
                    'separation_monitor.pid" ]; then'
                ),
                (
                    '  SEPARATION_PID=$(cat '
                    '"runs/$RUN_ID/'
                    'separation_monitor.pid")'
                ),
                "",
                (
                    '  if kill -0 '
                    '"$SEPARATION_PID" '
                    '2>/dev/null; then'
                ),
                (
                    '    echo "Stopping separation '
                    'monitor PID '
                    '$SEPARATION_PID"'
                ),
                (
                    '    kill -INT '
                    '"$SEPARATION_PID"'
                ),
                "    sleep 1",
                "  fi",
                "",
                (
                    '  rm -f '
                    '"runs/$RUN_ID/'
                    'separation_monitor.pid"'
                ),
                "fi",
                "",
                "# Stop existing pose logging",
                "./scripts/stop_pose_logging.sh",
                "",
                (
                    'echo "Pose and separation '
                    'logging stopped."'
                ),
            ]),

            "Analysis": "\n".join([
                "cd {PROJECT_DIR}",
                # Support both repository layouts used by this project.
                "if [ -f scripts/analyse_run.py ]; then",
                "  python3 scripts/analyse_run.py",
                "elif [ -f analyse_run.py ]; then",
                "  python3 analyse_run.py",
                "else",
                (
                    "  echo 'Analysis script not found in the project "
                    "root or scripts directory.'"
                ),
                "  exit 1",
                "fi",
            ]),
        }

    def context(self):
        """
        Returns a dictionary of context variables for
        command formatting.
        """

        project_dir = Path(
            self.project_dir_var.get()
        ).expanduser()

        project_gazebo_dir = (
            project_dir
            / "aerostack_examples"
            / "02_examples_gazebo_project"
            / "project_gazebo"
        )

        world_swarm_file = (
            project_gazebo_dir
            / "config/world_swarm.yaml"
        )

        return {
            "PROJECT_DIR":
                str(project_dir),

            "PROJECT_GAZEBO_DIR":
                str(project_gazebo_dir),

            "WORLD_SWARM_FILE":
                str(world_swarm_file),

            "MISSION_FILE":
                str(
                    Path(
                        self.mission_file_var.get()
                    ).expanduser()
                ),

            "RUN_ID":
                self.run_id_var.get().strip(),

            "RUN_LABEL":
                self.run_label_var.get().strip()
                or "baseline",

            "FIRST_WP_WAIT":
                str(
                    self.first_wp_wait_var.get()
                ),

            "NUM_UAVS":
                str(
                    self.num_uavs_var.get()
                ),

            "SEPARATION_WARNING":
                str(
                    self.separation_warning_var.get()
                ),

            "SEPARATION_CRITICAL":
                str(
                    self.separation_critical_var.get()
                ),
        }

    def render_command(self, name):
        """
        Render the command for the given workflow step
        by formatting it with the current context.
        """

        command = self.command_widgets[
            name
        ].get(
            "1.0",
            "end"
        ).strip()

        return command.format(
            **self.context()
        )

    def start_command(self, name):
        """
        Start the command for the given workflow step
        in a subprocess.
        """

        command = self.render_command(
            name
        )

        self.process_manager.start(
            name,
            command,
            cwd=str(
                Path(
                    self.project_dir_var.get()
                ).expanduser()
            )
        )

    def enqueue_log(
        self,
        source: str,
        message: str
    ) -> None:
        """
        Thread-safe entry point used by subprocess
        reader threads.
        """

        self.log_queue.put(
            (source, message)
        )

    def process_log_queue(self) -> None:
        """
        Drain queued log messages on the Tkinter
        main thread only.
        """

        if self._closing:
            return

        lines = []

        try:
            while len(lines) < 250:

                source, message = (
                    self.log_queue.get_nowait()
                )

                timestamp = (
                    datetime.now().strftime(
                        "%H:%M:%S"
                    )
                )

                lines.append(
                    f"[{timestamp}] "
                    f"[{source}] "
                    f"{message}\n"
                )

        except queue.Empty:
            pass

        if (
            lines
            and self.log_text.winfo_exists()
        ):

            self.log_text.configure(
                state="normal"
            )

            self.log_text.insert(
                "end",
                "".join(lines)
            )

            max_lines = 5000

            current_lines = int(
                self.log_text.index(
                    "end-1c"
                ).split(".")[0]
            )

            if current_lines > max_lines:
                self.log_text.delete(
                    "1.0",
                    (
                        f"{current_lines - max_lines}"
                        ".0"
                    )
                )

            self.log_text.see(
                "end"
            )

            self.log_text.configure(
                state="disabled"
            )

        self.after(
            50,
            self.process_log_queue
        )

    def update_status(self):
        """
        Update the status bar with the current
        running processes.
        """

        if self._closing:
            return

        running = [
            name
            for name in self.command_widgets
            if self.process_manager.is_running(
                name
            )
        ]

        if running:

            self.status_var.set(
                " | ".join(
                    f"{name}: running"
                    for name in running
                )
            )

        else:

            self.status_var.set(
                "Ready"
            )

        self.after(
            1000,
            self.update_status
        )

    def browse_project_dir(self):
        """
        Open a directory selection dialog to choose
        the project directory.
        """

        selected = filedialog.askdirectory(
            initialdir=self.project_dir_var.get()
        )

        if selected:
            self.project_dir_var.set(
                selected
            )

    def browse_mission_file(self):
        """
        Open a file selection dialog to choose the
        mission .pkl file.
        """

        selected = filedialog.askopenfilename(
            initialdir=self.project_dir_var.get(),
            filetypes=[
                (
                    "Mission files",
                    "*.pkl"
                ),
                (
                    "All files",
                    "*.*"
                ),
            ],
        )

        if selected:
            self.mission_file_var.set(
                selected
            )

    def new_run_id(self):
        """
        Generate a new run ID based on the current
        timestamp and the run label.
        """

        label = (
            self.run_label_var.get().strip()
            or "baseline"
        )

        self.run_id_var.set(
            (
                f"{label}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        )

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def copy_log(self):
        """
        Copy the contents of the log text widget
        to the clipboard.
        """

        self.clipboard_clear()

        self.clipboard_append(
            self.log_text.get(
                "1.0",
                "end"
            )
        )

    def on_close(self):
        """
        Handle the window close event.
        Stop all running subprocesses and destroy
        the main window.
        """

        self._closing = True

        running = [
            name
            for name in self.command_widgets
            if self.process_manager.is_running(
                name
            )
        ]

        if running:
            self.process_manager.stop_all()

        self.destroy()



# V7 additions: all Tk drawing stays on the main thread. ROS is optional.
import json
import math
import time
import traceback
from collections import deque
from itertools import combinations
from tkinter import messagebox, simpledialog


class RosTelemetryWorker:
    """Discover configured ROS topics, retain only the latest sample per field."""
    def __init__(self, namespaces, templates, log):
        self.namespaces, self.templates, self.log = namespaces, templates, log
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.pending = {}
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def emit(self, namespace, field, value):
        with self.lock:
            self.pending[(namespace, field)] = (time.monotonic(), value)

    def drain(self):
        with self.lock:
            result, self.pending = self.pending, {}
        return result

    def run(self):
        context = node = executor = None
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from rosidl_runtime_py.utilities import get_message
            context = Context()
            rclpy.init(context=context)
            node = rclpy.create_node('tk_gcs_' + str(os.getpid()), context=context)
            # Match the executor to this worker's initialized ROS context.
            # rclpy.spin_once(node) otherwise uses the default/global executor.
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            subscriptions, next_discovery = {}, 0.0
            self._last_clock = None
            self._clock_subscription = node.create_subscription(
                get_message('rosgraph_msgs/msg/Clock'), '/clock',
                lambda msg: self.callback('__system__', 'clock', msg), qos_profile_sensor_data)
            self.log('Telemetry', 'ROS connected; waiting for configured topics.')
            while not self.stop_event.is_set():
                if time.monotonic() >= next_discovery:
                    graph = dict(node.get_topic_names_and_types())
                    for ns in self.namespaces:
                        for field, template in self.templates.items():
                            topic = template.replace('{ns}', ns)
                            if (ns, field) in subscriptions or topic not in graph:
                                continue
                            types = graph[topic]
                            if len(types) != 1:
                                continue
                            expected = {'pose': 'geometry_msgs/msg/PoseStamped',
                                        'speed': 'geometry_msgs/msg/TwistStamped',
                                        'battery': 'sensor_msgs/msg/BatteryState',
                                        'gps': 'sensor_msgs/msg/NavSatFix'}
                            if field in expected and types[0] != expected[field]:
                                continue
                            try:
                                cls = get_message(types[0])
                                subscriptions[(ns, field)] = node.create_subscription(
                                    cls, topic, lambda msg, n=ns, f=field: self.callback(n, f, msg),
                                    qos_profile_sensor_data)
                                self.log('Telemetry', f'{ns}: {field} ← {topic}')
                            except Exception as exc:
                                self.log('Telemetry', f'{topic}: {exc}')
                    next_discovery = time.monotonic() + 3
                executor.spin_once(timeout_sec=0.1)
        except ImportError as exc:
            self.log('Telemetry', f'ROS import failed: {exc}. Source ROS Humble before launching.')
            self.log('Telemetry', traceback.format_exc())
        except Exception:
            self.log('Telemetry', 'ROS worker failed:\n' + traceback.format_exc())
        finally:
            # Stop the executor before destroying its node and context.
            for label, cleanup in (
                ('executor', lambda: executor.shutdown() if executor is not None else None),
                ('node', lambda: node.destroy_node() if node is not None else None),
                ('context', lambda: context.shutdown() if context is not None and context.ok() else None),
            ):
                try:
                    cleanup()
                except Exception:
                    self.log('Telemetry', f'ROS {label} cleanup failed:\n' + traceback.format_exc())

    def callback(self, ns, field, msg):
        try:
            if field == 'clock':
                stamp = (msg.clock.sec, msg.clock.nanosec)
                if stamp != self._last_clock:
                    self._last_clock = stamp
                    self.emit(ns, field, stamp)
                return
            if field == 'pose':
                p, q = msg.pose.position, msg.pose.orientation
                values = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                if not all(math.isfinite(v) for v in values):
                    return
                norm = math.sqrt(sum(v*v for v in values[3:]))
                if norm < 1e-9:
                    return
                x, y, z, w = [v/norm for v in values[3:]]
                roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
                pitch = math.asin(max(-1, min(1, 2*(w*y-z*x))))
                yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                value = dict(x=p.x, y=p.y, z=p.z, roll=roll, pitch=pitch,
                             yaw=yaw, frame=msg.header.frame_id)
            elif field == 'speed':
                v = msg.twist.linear
                value = math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
                if not math.isfinite(value):
                    return
            elif field == 'battery':
                value = {'percent': msg.percentage, 'voltage': msg.voltage}
            elif field == 'gps':
                # NavSatFix does not identify RTK float/fixed reliably.
                value = 'NO FIX' if msg.status.status < 0 else 'FIX (RTK unknown)'
            else:
                value = {}
                for key in ('armed', 'offboard', 'state', 'status', 'mode'):
                    if hasattr(msg, key):
                        field_value = getattr(msg, key)
                        if isinstance(field_value, (bool, int, float, str)):
                            value[key] = field_value
                        elif hasattr(field_value, 'state'):
                            value[key] = field_value.state
            self.emit(ns, field, value)
        except (AttributeError, TypeError, ValueError):
            pass


class RosTelemetry:
    """ROS runs in a separate process; only the Tk main thread receives data."""
    def __init__(self, namespaces, templates, log):
        import socket
        import sys
        self.log = log
        self.stop_event = threading.Event()
        self._reported_exit = False
        self.channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.channel.setblocking(False)
        try:
            self.process = subprocess.Popen(
                [sys.executable, '-X', 'faulthandler', str(Path(__file__).resolve()),
                 '--ros-telemetry-worker', str(child.fileno()),
                 json.dumps(namespaces), json.dumps(templates)],
                pass_fds=(child.fileno(),), start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
        except Exception:
            self.channel.close()
            raise
        finally:
            child.close()

    def is_alive(self):
        code = self.process.poll()
        if code is not None and not self._reported_exit:
            self._reported_exit = True
            self.channel.close()
            self.log('Telemetry', f'ROS process exited with code {code}.')
        return code is None

    def stop(self):
        if self.stop_event.is_set():
            return
        self.stop_event.set()
        if self.process.poll() is None:
            self.process.terminate()

    def drain(self):
        result = {}
        if self.channel.fileno() < 0:
            return result
        for _ in range(500):
            try:
                data = self.channel.recv(65536)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                packet = json.loads(data)
                if packet['kind'] == 'log':
                    self.log('Telemetry', packet['text'])
                else:
                    result[(packet['namespace'], packet['field'])] = (packet['time'], packet['value'])
            except (ValueError, KeyError, TypeError):
                continue
        return result


def run_ros_worker():
    import socket
    import sys
    channel = socket.socket(fileno=int(sys.argv[2]))
    channel.setblocking(False)
    worker = RosTelemetryWorker.__new__(RosTelemetryWorker)
    worker.namespaces = json.loads(sys.argv[3])
    worker.templates = json.loads(sys.argv[4])
    worker.stop_event = threading.Event()
    def send(packet):
        try:
            channel.send(json.dumps(packet).encode('utf-8'))
        except (BlockingIOError, OSError):
            # Drop packets under load instead of blocking ROS or Tk.
            pass
    worker.log = lambda source, text: send({'kind': 'log', 'text': text})
    worker.emit = lambda ns, field, value: send({
        'kind': 'sample', 'namespace': ns, 'field': field,
        'time': time.monotonic(), 'value': value})
    signal.signal(signal.SIGTERM, lambda *_: worker.stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: worker.stop_event.set())
    try:
        worker.run()
    finally:
        channel.close()


# V8: mission-oriented layout and status. All widget access is on Tk's thread.
import re
import shlex
import sys
import pickle
import hashlib


def parse_route_data(data, namespaces, frame=''):
    """Accept explicit coordinate routes only. Never guess permutation semantics."""
    if not isinstance(data, dict):
        raise ValueError('Expected a dictionary containing routes or paths.')
    frame = data.get('frame_id', frame)
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError('Set the route coordinate frame in Setup first.')
    if 'routes' in data:
        routes = data['routes']
    elif 'paths' in data:
        routes = data['paths']
    elif set(data).issubset(set(namespaces)) and data:
        routes = data
    else:
        raise ValueError('Unsupported mission structure. Available keys: ' + ', '.join(map(str, data.keys())) +
                         '. Expected routes/paths containing explicit Nx3 coordinates; waypoint indices are not guessed.')
    if not isinstance(routes, dict):
        if len(routes) != len(namespaces):
            raise ValueError('Route count does not match configured namespaces.')
        routes = dict(zip(namespaces, routes))
    clean = {}
    for ns, points in routes.items():
        if ns not in namespaces:
            raise ValueError(f'Route namespace {ns!r} is not in the configured fleet.')
        if len(points) == 0:
            raise ValueError(f'{ns} has an empty route.')
        values = []
        for p in points:
            if len(p) != 3 or not all(math.isfinite(float(v)) for v in p):
                raise ValueError(f'{ns}: expected finite [x, y, z] coordinates, not waypoint indices.')
            values.append(tuple(float(v) for v in p))
        clean[ns] = values
    if not clean:
        raise ValueError('No routes found.')
    return clean, frame.strip()


class RouteUnpickler(pickle.Unpickler):
    """Load plain data and NumPy arrays; reject arbitrary project classes/functions."""
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype'),
                   ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
                   ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'),
                   ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer')}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unsupported pickle class {module}.{name}; export coordinate routes to JSON.')
        return super().find_class(module, name)


class GroundControlDashboard(Dashboard):
    COLORS = ['#087e8b', '#b75e00', '#7545b8', '#267549', '#b22a56']
    STEPS = [('Gazebo', '1  Gazebo'), ('Aerostack2', '2  Aerostack2'),
             ('GroundStation', '3  RViz / ground station'), ('Planner', '4  Plan routes'),
             ('StartLogging', '5  Start logging'), ('Mission', '6  Run mission'),
             ('StopLogging', '7  Stop logging'), ('Analysis', '8  Analyse run')]

    def __init__(self):
        self.telemetry = None
        self.samples, self.trails, self.routes = {}, {}, {}
        self.trail_starts = {}
        self.route_frame = self._display_frame = ''
        self.map_bounds = (-50., 50., -50., 50.)
        self.map_image = self.map_photo = None
        self.map_frame, self.image_bounds = '', None
        self.route_source = None
        self.route_digest = None
        self.templates = {'pose': '/{ns}/self_localization/pose', 'speed': '/{ns}/self_localization/twist',
                          'battery': '/{ns}/sensor_measurements/battery', 'gps': '/{ns}/sensor_measurements/gps',
                          'platform': '/{ns}/platform/info'}
        self.ui_events = queue.Queue(maxsize=2000)
        self.events = deque(maxlen=100)
        self.starts, self.finished, self.failures, self.stopping = {}, {}, set(), set()
        self.mission_started = self.mission_ended = None
        self.logging_state, self.active_run = 'Not started', None
        self._last_run_signature = None
        self._last_log_signature = None
        self._log_bytes_changed = 0.
        self._last_disk_check = 0.
        self._last_links, self._last_pair_states = {}, {}
        self.namespaces = ['drone0', 'drone1', 'drone2']
        self._pixel_vehicles = {}
        self._map_transform = None
        self._closing_worker = None
        super().__init__()
        self.title('Multi-UAV Ground Control • V8.1')
        self.geometry(f'{min(1440, self.winfo_screenwidth()-60)}x{min(920, self.winfo_screenheight()-100)}')
        self.minsize(980, 650)
        self.run_id_var.set('No run created')
        self.after(100, self.refresh_gcs)

    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.', background='#dedede', foreground='#111111', font=('DejaVu Sans', 10))
        style.configure('TButton', padding=(7, 4), background='#dedede')
        style.map('TButton', background=[('active', '#cccccc')], foreground=[('disabled', '#777777')])
        style.configure('Next.TButton', background='#eeeeee', font=('DejaVu Sans', 10, 'bold'))
        style.configure('TNotebook.Tab', padding=(15, 7), background='#cccccc')
        style.map('TNotebook.Tab', background=[('selected', '#eeeeee')])
        style.configure('TEntry', fieldbackground='#f7f7f7')
        style.configure('TSpinbox', fieldbackground='#f7f7f7')
        style.map('TCombobox', fieldbackground=[('readonly', '#f7f7f7')], foreground=[('readonly', '#111111')])
        style.configure('Treeview', rowheight=26, fieldbackground='#f5f5f5', background='#f5f5f5')
        style.configure('Treeview.Heading', background='#dddddd', font=('DejaVu Sans', 9, 'bold'))
        style.map('Treeview', background=[('selected', '#c8d0d5')], foreground=[('selected', '#111111')])
        self.configure(background='#dedede')
        self.names_var = tk.StringVar(value=','.join(self.namespaces))
        self.route_frame_var = tk.StringVar(value='earth')
        self.selected = tk.StringVar(value=self.namespaces[0])
        self.follow_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value='Ready')
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill='both', expand=True)
        self.gcs = self.build_gcs(self.notebook)
        self.notebook.add(self.gcs, text='Mission / GCS')
        self.setup_tab = self._build_control_tab(self.notebook)
        self.notebook.add(self.setup_tab, text='Setup')
        self.notebook.add(self._build_commands_tab(self.notebook), text='Commands')
        self.logs_tab = self._build_logs_tab(self.notebook)
        self.notebook.add(self.logs_tab, text='Logs')
        self.log_text.configure(bg='#f7f7f7', fg='#111111')

    def _scroll_area(self, parent):
        outer = ttk.Frame(parent)
        canvas = tk.Canvas(outer, bg='#dedede', highlightthickness=0, width=180, height=100)
        bar = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        bar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        inner = ttk.Frame(canvas)
        handle = canvas.create_window(0, 0, window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(handle, width=e.width))
        canvas.configure(yscrollcommand=bar.set)
        return outer, inner

    def _build_control_tab(self, parent):
        outer, frame = self._scroll_area(parent)
        frame.configure(padding=12)
        project = ttk.LabelFrame(frame, text='Project and fleet', padding=10)
        project.pack(fill='x', pady=5)
        project.columnconfigure(1, weight=1)
        self._entry_row(project, 'Project directory', self.project_dir_var, self.browse_project_dir, 0)
        self._entry_row(project, 'Mission .pkl', self.mission_file_var, self.browse_mission_file, 1)
        ttk.Label(project, text='UAV namespaces').grid(row=2, column=0, sticky='w', pady=6)
        self.names_entry = ttk.Entry(project, textvariable=self.names_var)
        self.names_entry.grid(row=2, column=1, sticky='ew', padx=4)
        ttk.Button(project, text='Apply fleet', command=self.apply_fleet).grid(row=2, column=2)
        ttk.Label(project, text='Fleet names drive telemetry and separation. Simulator vehicles come from world_swarm.yaml; pose logging uses your existing script.', wraplength=850).grid(row=3, column=0, columnspan=3, sticky='w', pady=5)
        row = ttk.Frame(project); row.grid(row=4, column=0, columnspan=3, sticky='w')
        ttk.Button(row, text='ROS topic settings', command=self.edit_topics).pack(side='left')
        ttk.Button(row, text='Export requirements.txt', command=self.export_requirements).pack(side='left', padx=8)
        run = ttk.LabelFrame(frame, text='Mission and logging', padding=10); run.pack(fill='x', pady=8)
        ttk.Label(run, text='Run label').grid(row=0, column=0, sticky='w')
        ttk.Entry(run, textvariable=self.run_label_var, width=30).grid(row=0, column=1, sticky='w', padx=5)
        ttk.Label(run, text='Actual run folder').grid(row=1, column=0, sticky='w', pady=8)
        ttk.Entry(run, textvariable=self.run_id_var, state='readonly', width=65).grid(row=1, column=1, columnspan=3, sticky='ew', padx=5)
        self._spin_row(run, 'First waypoint wait (s)', self.first_wp_wait_var, 0, 60, 2, 0, .5)
        self._spin_row(run, 'Warning separation (m)', self.separation_warning_var, 0, 100, 3, 0, .5)
        self._spin_row(run, 'Critical separation (m)', self.separation_critical_var, 0, 100, 3, 2, .5)
        ttk.Label(run, text='Wind, payload and waypoint noise are not applied by this dashboard. Configure them in the simulator/planner.', wraplength=850).grid(row=4, column=0, columnspan=4, sticky='w', pady=10)
        maps = ttk.LabelFrame(frame, text='Routes and map', padding=10); maps.pack(fill='x', pady=8)
        ttk.Label(maps, text='Coordinate frame').grid(row=0, column=0, sticky='w')
        ttk.Entry(maps, textvariable=self.route_frame_var, width=25).grid(row=0, column=1, padx=5)
        ttk.Button(maps, text='Apply display frame', command=self.apply_frame).grid(row=0, column=2)
        for i, (label, callback) in enumerate([('Load mission routes', self.load_mission_routes), ('Load route JSON', self.load_routes),
                    ('Map image', self.load_map), ('Calibrate image bounds', self.edit_bounds), ('Remove image', self.remove_image)]):
            ttk.Button(maps, text=label, command=callback).grid(row=1+i//3, column=i%3, sticky='ew', padx=3, pady=5)
        ttk.Label(maps, text='Mission route import accepts explicit Nx3 coordinates under routes/paths. Other DECK-GA pickle structures require an adapter; no route order is guessed. Images must be aligned to +X right and +Y up.', wraplength=850).grid(row=3, column=0, columnspan=3, sticky='w', pady=8)
        ttk.Button(frame, text='Clean old simulation processes', command=lambda: self.start_command('Clean')).pack(anchor='w', pady=8)
        return outer

    def build_gcs(self, parent):
        frame = ttk.Frame(parent, padding=10)
        frame.columnconfigure(0, weight=1); frame.rowconfigure(4, weight=1)
        header = ttk.Frame(frame); header.grid(row=0, column=0, sticky='ew')
        ttk.Label(header, text='MULTI-UAV / MISSION CONTROL', font=('DejaVu Sans', 14, 'bold')).pack(side='left')
        self.link_label = ttk.Label(header, text='Disconnected'); self.link_label.pack(side='right')
        toolbar = ttk.Frame(frame); toolbar.grid(row=1, column=0, sticky='ew', pady=7)
        self.connect_button = ttk.Button(toolbar, text='Connect ROS', command=self.connect_ros); self.connect_button.pack(side='left')
        ttk.Button(toolbar, text='Disconnect', command=self.disconnect_ros).pack(side='left', padx=4)
        ttk.Button(toolbar, text='Setup', command=lambda: self.notebook.select(self.setup_tab)).pack(side='left')
        ttk.Button(toolbar, text='Stop processes', command=self.stop_all_async).pack(side='right')
        ttk.Label(toolbar, text='Process stop does not land UAVs.').pack(side='right', padx=10)
        summary = ttk.Frame(frame); summary.grid(row=2, column=0, sticky='ew', pady=(0, 8))
        self.summary_vars = {}
        for i, title in enumerate(('MISSION', 'FLEET', 'LOGGING', 'ELAPSED', 'CLOSEST PAIR')):
            summary.columnconfigure(i, weight=1)
            box = ttk.LabelFrame(summary, text=title, padding=(7, 5)); box.grid(row=0, column=i, sticky='nsew', padx=2)
            var = tk.StringVar(value='—'); self.summary_vars[title] = var
            ttk.Label(box, textvariable=var, wraplength=160).pack(anchor='w')
        # Disclosure buttons stay visible even when the corresponding panels close.
        # Hidden panels retain widgets and continue receiving telemetry updates.
        disclosures = ttk.Frame(frame)
        disclosures.grid(row=3, column=0, sticky='ew', pady=(0, 7))
        self._section_open = {key: False for key in ('workflow', 'vehicle', 'fleet', 'separation')}
        self._section_titles = {'workflow': 'Workflow', 'vehicle': 'Vehicle details',
                                'fleet': 'Fleet telemetry', 'separation': 'Separation'}
        self._section_buttons = {}
        for column, (key, title) in enumerate(self._section_titles.items()):
            disclosures.columnconfigure(column, weight=1)
            button = ttk.Button(disclosures, text='▸ ' + title,
                                command=lambda section=key: self.toggle_section(section))
            button.grid(row=0, column=column, sticky='ew', padx=2)
            self._section_buttons[key] = button
        self._expand_button = ttk.Button(disclosures, text='Expand all', command=self.toggle_all_sections)
        self._expand_button.grid(row=0, column=4, padx=(8, 0))
        self._lower_panel_height = 190
        self.vertical = tk.PanedWindow(frame, orient='vertical', bg='#dedede', sashwidth=7, showhandle=True, bd=0)
        self.vertical.grid(row=4, column=0, sticky='nsew')
        top = ttk.Frame(self.vertical); top.columnconfigure(1, weight=1); top.rowconfigure(0, weight=1)
        self.vertical.add(top, minsize=180, stretch='always')
        left_outer, left = self._scroll_area(top); left_outer.grid(row=0, column=0, sticky='ns', padx=(0,8)); left_outer.configure(width=208)
        ttk.Label(left, text='WORKFLOW', font=('DejaVu Sans', 10, 'bold')).pack(anchor='w', pady=(0,6))
        self.step_buttons, self.step_labels = {}, {}
        for name, title in self.STEPS:
            box = ttk.Frame(left); box.pack(fill='x', pady=2)
            button = ttk.Button(box, text=title, command=lambda n=name:self.start_command(n)); button.pack(fill='x')
            state = ttk.Label(box, text='Not started', font=('DejaVu Sans', 9)); state.pack(anchor='w', padx=7)
            self.step_buttons[name], self.step_labels[name] = button, state
        center = ttk.Frame(top); center.grid(row=0, column=1, sticky='nsew'); center.columnconfigure(0,weight=1); center.rowconfigure(1,weight=1)
        self.map_title = ttk.Label(center,text='LOCAL MAP'); self.map_title.grid(row=0,column=0,sticky='w',pady=(0,5))
        self.canvas = tk.Canvas(center, width=300, height=180, bg='#eeeeee', highlightthickness=0); self.canvas.grid(row=1,column=0,sticky='nsew')
        self.canvas.bind('<ButtonPress-1>',self.map_press); self.canvas.bind('<B1-Motion>',self.map_drag)
        self.canvas.bind('<ButtonRelease-1>',self.map_release)
        self.canvas.bind('<MouseWheel>',lambda e:self.zoom_map(.8 if e.delta>0 else 1.25,e.x,e.y))
        self.canvas.bind('<Button-4>',lambda e:self.zoom_map(.8,e.x,e.y))
        self.canvas.bind('<Button-5>',lambda e:self.zoom_map(1.25,e.x,e.y))
        row=ttk.Frame(center);row.grid(row=2,column=0,sticky='ew',pady=4)
        for text,command in [('Fit all',self.fit_map),('+',lambda:self.zoom_map(.8)),('−',lambda:self.zoom_map(1.25)),('Clear trails',self.clear_trails)]:
            ttk.Button(row,text=text,command=command,width=10 if len(text)>2 else 3).pack(side='left',padx=2)
        ttk.Checkbutton(row,text='Follow',variable=self.follow_var).pack(side='left',padx=4)
        ttk.Label(center,text='Solid: flown   Dashed: planned   S: start   Faded: stale',font=('DejaVu Sans',9)).grid(row=3,column=0,sticky='w')
        right_outer,right=self._scroll_area(top);right_outer.grid(row=0,column=2,sticky='ns',padx=(8,0));right_outer.configure(width=230)
        ttk.Label(right,text='SELECTED VEHICLE',font=('DejaVu Sans',10,'bold')).pack(anchor='w',pady=(0,6))
        self.selector=ttk.Combobox(right,textvariable=self.selected,values=self.namespaces,state='readonly',width=22);self.selector.pack(fill='x')
        self.selector.bind('<<ComboboxSelected>>',lambda e:self.select_vehicle(self.selected.get()))
        self.details=ttk.Label(right,text='Waiting for telemetry',justify='left',wraplength=210);self.details.pack(anchor='w',pady=8)
        self.attitude=tk.Canvas(right,width=200,height=125,bg='#eeeeee',highlightthickness=0);self.attitude.pack(fill='x')
        ttk.Label(right,text='Separation monitoring only.\nNo automatic avoidance.',font=('DejaVu Sans',9)).pack(anchor='w',pady=8)
        bottom=ttk.Frame(self.vertical);bottom.rowconfigure(0,weight=1);bottom.columnconfigure(0,weight=3);bottom.columnconfigure(1,weight=2)
        self.vertical.add(bottom,minsize=155,height=190,stretch='never')
        fleet_box=ttk.LabelFrame(bottom,text='FLEET TELEMETRY',padding=4);fleet_box.grid(row=0,column=0,sticky='nsew',padx=(0,5))
        self.fleet=self.make_table(fleet_box,[('vehicle','UAV',85),('link','POSE STATUS',140),('z','Z (m)',65),('speed','m/s',60),('battery','BATTERY',80),('mode','CONTROL',110)])
        self.fleet.bind('<<TreeviewSelect>>',self.select_from_table)
        sep_box=ttk.LabelFrame(bottom,text='3D SEPARATION',padding=4);sep_box.grid(row=0,column=1,sticky='nsew')
        self.separation=self.make_table(sep_box,[('pair','PAIR',120),('distance','m',70),('state','STATUS',135)])
        for tag,colour in [('CRITICAL','#f0cdcd'),('WARNING','#f2e3c6'),('OK','#edf2ec'),('UNKNOWN','#eeeeee')]:
            self.separation.tag_configure(tag,background=colour,foreground='#111111')
        for i,ns in enumerate(self.namespaces):self.fleet.insert('', 'end', iid=ns, values=(ns,'No data','—','—','—','—'))
        strip=ttk.Frame(frame);strip.grid(row=5,column=0,sticky='ew',pady=(7,0));strip.columnconfigure(0,weight=1)
        self.event_var=tk.StringVar(value='Ready. Start the simulator and stack, then connect ROS.')
        self.event_label=ttk.Label(strip,textvariable=self.event_var,wraplength=750);self.event_label.grid(row=0,column=0,sticky='w')
        ttk.Button(strip,text='Events',command=self.show_events).grid(row=0,column=1,padx=4)
        ttk.Button(strip,text='Full log',command=lambda:self.notebook.select(self.logs_tab)).grid(row=0,column=2)
        self._section_frames = {'workflow': left_outer, 'vehicle': right_outer,
                                'fleet': fleet_box, 'separation': sep_box}
        self._lower_panel = bottom
        self._apply_section_layout()
        return frame

    def toggle_section(self, section):
        self._section_open[section] = not self._section_open[section]
        self._apply_section_layout()

    def toggle_all_sections(self):
        expand = not all(self._section_open.values())
        for section in self._section_open:
            self._section_open[section] = expand
        self._apply_section_layout()

    def _apply_section_layout(self):
        # Keep the lower splitter only while at least one table is expanded.
        # Preserve its user-adjusted height when collapsing both tables.
        attached = str(self._lower_panel) in tuple(map(str, self.vertical.panes()))
        lower_visible = self._section_open['fleet'] or self._section_open['separation']
        if attached and not lower_visible:
            height = self._lower_panel.winfo_height()
            if height > 1:
                self._lower_panel_height = max(155, height)
            self.vertical.forget(self._lower_panel)
        for section, panel in self._section_frames.items():
            if self._section_open[section]:
                panel.grid()
            else:
                panel.grid_remove()
            arrow = '▾ ' if self._section_open[section] else '▸ '
            self._section_buttons[section].configure(text=arrow + self._section_titles[section])
        self._lower_panel.columnconfigure(0, weight=3 if self._section_open['fleet'] else 0)
        self._lower_panel.columnconfigure(1, weight=2 if self._section_open['separation'] else 0)
        if lower_visible and not attached:
            available = self.vertical.winfo_height()
            # Leave space for the map when expanding on a small screen.
            height = min(self._lower_panel_height, max(155, available - 195))
            self.vertical.add(self._lower_panel, minsize=155, height=height, stretch='never')
        self._expand_button.configure(text='Collapse all' if all(self._section_open.values()) else 'Expand all')

    def make_table(self,parent,columns):
        parent.rowconfigure(0,weight=1);parent.columnconfigure(0,weight=1)
        table=ttk.Treeview(parent,columns=[c[0] for c in columns],show='headings',height=4,selectmode='browse')
        table.grid(row=0,column=0,sticky='nsew')
        for key,label,width in columns:
            table.heading(key,text=label);table.column(key,width=width,minwidth=width,anchor='center')
        y=ttk.Scrollbar(parent,orient='vertical',command=table.yview);y.grid(row=0,column=1,sticky='ns')
        x=ttk.Scrollbar(parent,orient='horizontal',command=table.xview);x.grid(row=1,column=0,sticky='ew')
        table.configure(yscrollcommand=y.set,xscrollcommand=x.set)
        return table

    def add_event(self,text):
        line=f'{datetime.now():%H:%M:%S}  {text}'
        self.events.append(line);self.event_var.set(line)

    def show_events(self):
        win=tk.Toplevel(self);win.title('Mission events');win.geometry('820x400')
        text=tk.Text(win,wrap='word',bg='#f7f7f7',fg='#111111');text.pack(fill='both',expand=True)
        text.insert('end','\n'.join(self.events));text.configure(state='disabled')

    def enqueue_log(self,source,message):
        super().enqueue_log(source,message)
        try:self.ui_events.put_nowait((source,message))
        except queue.Full:pass

    def handle_events(self):
        for _ in range(300):
            try:source,text=self.ui_events.get_nowait()
            except queue.Empty:break
            text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',text).strip()
            if text.startswith('$ '):continue
            lower=text.lower()
            if 'failed' in lower or '[error]' in lower or 'service returned failure' in lower:
                self.failures.add(source);self.add_event(f'{source}: {text[-220:]}')
            elif source=='StartLogging' and text=='Pose and separation logging started.':
                self.logging_state='Started · verifying';self.add_event(text)
            elif source=='StopLogging' and text=='Pose and separation logging stopped.':
                self.logging_state='Stopped';self.add_event(text)
            elif source=='Requirements':self.add_event(text)
            elif source=='Telemetry' and ('exited' in lower or 'connected' in lower):self.add_event(text)

    def apply_fleet(self):
        names=[x.strip().strip('/') for x in self.names_var.get().split(',') if x.strip()]
        if not names or len(names)>20 or len(names)!=len(set(names)) or any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*',n) for n in names):
            messagebox.showerror('Fleet','Enter 1–20 unique valid namespaces, separated by commas.');return False
        if names==self.namespaces:return True
        if (self.telemetry and self.telemetry.is_alive()) or self.process_manager.is_running('Mission') or self.logging_state not in ('Not started','Stopped'):
            messagebox.showinfo('Fleet','Disconnect telemetry and stop the mission/logging before changing the fleet.');return False
        self.namespaces=names;self.num_uavs_var.set(len(names));self.selector.configure(values=names)
        self.selected.set(names[0]);self.samples.clear();self.clear_trails();self.routes.clear();self.route_source=None
        self.fleet.delete(*self.fleet.get_children())
        for ns in names:self.fleet.insert('','end',iid=ns,values=(ns,'No data','—','—','—','—'))
        self._last_links.clear();self._last_pair_states.clear();self.add_event(f'Fleet applied: {", ".join(names)}')
        return True

    def connect_ros(self):
        if not self.apply_fleet():return
        if self.telemetry and self.telemetry.is_alive():return
        try:
            self.telemetry=RosTelemetry(self.namespaces,self.templates.copy(),self.enqueue_log)
            self.add_event('Connecting ROS; waiting for fresh poses.')
        except Exception as exc:messagebox.showerror('ROS',str(exc))

    def disconnect_ros(self):
        if self.telemetry:self.telemetry.stop()
        self.add_event('Disconnected. Last known positions retained.')

    def edit_topics(self):
        win=tk.Toplevel(self);win.title('ROS topics — reconnect to apply');entries={}
        for i,(field,value) in enumerate(self.templates.items()):
            ttk.Label(win,text=field).grid(row=i,column=0,padx=8,pady=6)
            var=tk.StringVar(value=value);entries[field]=var
            ttk.Entry(win,textvariable=var,width=58).grid(row=i,column=1,padx=8)
        def save():
            self.templates={k:v.get().strip() for k,v in entries.items()};win.destroy()
        ttk.Label(win,text='{ns} is replaced by each configured namespace.').grid(row=5,column=0,columnspan=2,pady=8)
        ttk.Button(win,text='Save',command=save).grid(row=6,column=1,pady=8)

    def context(self):
        context=super().context()
        for key in ('PROJECT_DIR','PROJECT_GAZEBO_DIR','WORLD_SWARM_FILE','MISSION_FILE','RUN_ID','RUN_LABEL'):
            context[key]=shlex.quote(context[key])
        context['NAMESPACES']=' '.join(shlex.quote(n) for n in self.namespaces)
        context['NUM_UAVS']=str(len(self.namespaces))
        return context

    def default_commands(self):
        commands=super().default_commands()
        # Direct namespace arguments replace a second, independently generated fleet.
        old='NAMESPACES=""\nfor ((i=0; i<{NUM_UAVS}; i++)); do\n  NAMESPACES="$NAMESPACES drone$i"\ndone'
        commands['StartLogging']=commands['StartLogging'].replace(old,'NAMESPACES="{NAMESPACES}"')
        # Run label controls the existing folder script; actual folder is read back.
        commands['StartLogging']='set -e\n'+commands['StartLogging']
        commands['StopLogging']='set -e\n'+commands['StopLogging']
        # Do not unlink DDS resources while detached ROS nodes may still use them.
        commands['Clean']='\n'.join(line for line in commands['Clean'].splitlines() if not line.startswith('rm -f /dev/shm/'))
        commands['Clean']=commands['Clean'].replace('and Fast DDS resources cleaned.','processes signalled. Restart the VM if stale DDS resources persist.')
        return commands

    def render_command(self,name):
        text=self.command_widgets[name].get('1.0','end').strip()
        # Preserve ordinary shell braces and user-edited command syntax.
        context=self.context()
        for key,value in context.items():text=text.replace('{'+key+'}',value)
        return text

    def start_command(self,name):
        if self._closing or self.process_manager.is_running(name):return
        self.stopping.discard(name)
        if name in ('StartLogging','Mission') and not self.apply_fleet():return
        if name=='Clean' and (self.process_manager.is_running('Mission') or self.logging_state not in ('Stopped','Not started')):
            messagebox.showinfo('Clean','Stop the mission process and logging first.');return
        if name=='StartLogging' and self.logging_state not in ('Not started','Stopped'):
            messagebox.showinfo('Logging','Logging has already been started. Stop logging before starting another run.');return
        if name=='Mission':
            if not all(self.sample(ns,'pose') for ns in self.namespaces):
                messagebox.showinfo('Mission not ready','Connect ROS and wait for fresh poses from every configured UAV.');return
            mission=Path(self.mission_file_var.get()).expanduser()
            if not mission.is_file():messagebox.showerror('Mission','Selected mission file does not exist.');return
            if self.route_source is not None or not self.routes:
                self.load_mission_routes(quiet=True)
            else:
                self.add_event('Displayed routes are an external preview, not verified against the execution pickle.')
        try:
            warning,critical=float(self.separation_warning_var.get()),float(self.separation_critical_var.get())
            if not math.isfinite(warning) or not math.isfinite(critical) or not 0<=critical<=warning:raise ValueError('Use 0 ≤ critical ≤ warning separation.')
            wait=float(self.first_wp_wait_var.get())
            if not math.isfinite(wait) or wait<0:raise ValueError('First waypoint wait must be finite and non-negative.')
            command=self.render_command(name)
            if not Path(self.project_dir_var.get()).expanduser().is_dir():raise ValueError('Project directory does not exist.')
        except (ValueError,tk.TclError) as exc:messagebox.showerror('Setup',str(exc));return
        if name=='StartLogging':
            self._last_run_signature=self.latest_run_signature();self.logging_state='Starting';self.active_run=None
            self._last_log_signature=None;self.run_id_var.set('Waiting for run folder')
        self.process_manager.start(name,command,cwd=str(Path(self.project_dir_var.get()).expanduser()))
        managed=self.process_manager.processes.get(name)
        if managed is None:
            if name=='StartLogging':self.logging_state='Start failed'
            return
        self.starts[name]=time.monotonic();self.finished.pop(name,None);self.failures.discard(name)
        if name=='Mission':self.mission_started=time.monotonic();self.mission_ended=None
        self.add_event(f'{name} command started.')

    def latest_run_signature(self):
        path=Path(self.project_dir_var.get()).expanduser()/'runs/latest_run.txt'
        try:return (path.stat().st_mtime_ns,path.read_text().strip())
        except OSError:return None

    def inspect_logging(self):
        if self.logging_state in ('Not started','Stopped'):return
        sig=self.latest_run_signature()
        root=Path(self.project_dir_var.get()).expanduser()/'runs'
        if self.active_run is None and sig and sig!=self._last_run_signature:
            folder=(root/sig[1]).resolve()
            if folder.parent==root.resolve() and folder.is_dir():
                self.active_run=folder;self.run_id_var.set(str(folder));self.add_event(f'Run folder: {folder.name}')
        if self.active_run is None:return
        try:
            files=list((self.active_run/'pose_csv').glob('*.csv'))
            sizes=tuple(sorted((p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in files))
            pid_path=self.active_run/'separation_monitor.pid'
            pid=int(pid_path.read_text().strip()) if pid_path.exists() else 0
            alive=False
            if pid>0:
                try:os.kill(pid,0);alive=True
                except ProcessLookupError:pass
            if self._last_log_signature is not None and sizes!=self._last_log_signature:
                self._log_bytes_changed=time.monotonic()
            self._last_log_signature=sizes
            if alive and time.monotonic()-self._log_bytes_changed<6:self.logging_state='Recording'
            elif alive:self.logging_state='Started · no recent writes'
            else:self.logging_state='Check logger processes'
        except (OSError,ValueError):self.logging_state='Check log files'

    def stop_all_async(self):
        if self._closing_worker and self._closing_worker.is_alive():return
        self.stopping.update(n for n in self.process_manager.processes if self.process_manager.is_running(n))
        self._closing_worker=threading.Thread(target=self.process_manager.stop_all,daemon=True);self._closing_worker.start()
        self.add_event('Stopping managed processes. Detached logging/launch sessions may remain; use Stop logging for the recorded run.')

    def export_requirements(self):
        target=filedialog.asksaveasfilename(initialdir=self.project_dir_var.get(),initialfile='requirements.txt',defaultextension='.txt')
        if not target:return
        def work():
            try:
                result=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True,timeout=60)
                Path(target).write_text(result.stdout)
                self.enqueue_log('Requirements',f'Exported {target}. ROS/system dependencies still require apt/rosdep.')
            except Exception as exc:self.enqueue_log('Requirements',f'Export failed: {exc}')
        threading.Thread(target=work,daemon=True).start()
        self.add_event('Exporting packages from the Python environment running this dashboard.')

    @staticmethod
    def file_digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def load_mission_routes(self, quiet=False):
        path=Path(self.mission_file_var.get()).expanduser()
        try:
            with path.open('rb') as f:data=RouteUnpickler(f).load()
            routes,frame=parse_route_data(data,self.namespaces,self.route_frame_var.get())
            self.routes,self.route_frame=routes,frame;self.route_source=path.resolve();self.route_digest=self.file_digest(path)
            self._display_frame=frame;self.fit_map();self.add_event(f'Routes loaded from mission: {path.name}')
        except Exception as exc:
            if self.route_source is not None:
                self.routes.clear();self.route_source=None
            if quiet:self.add_event('Mission route preview unavailable: '+str(exc)[:180])
            else:messagebox.showerror('Mission routes',str(exc))

    def load_routes(self):
        path=filedialog.askopenfilename(filetypes=[('Coordinate route JSON','*.json')])
        if not path:return
        try:
            routes,frame=parse_route_data(json.loads(Path(path).read_text()),self.namespaces,self.route_frame_var.get())
            self.routes,self.route_frame=routes,frame;self.route_source=None;self.route_digest=None
            self._display_frame=frame;self.fit_map();self.add_event('External route preview loaded; not linked to the execution pickle.')
        except Exception as exc:messagebox.showerror('Routes',str(exc))

    def load_map(self):
        path=filedialog.askopenfilename(filetypes=[('Map image','*.png *.jpg *.jpeg')])
        if not path:return
        try:
            from PIL import Image
            image=Image.open(path);image.load()
            if not self.edit_bounds():return
            self.map_image=image.convert('RGB');self.map_frame=self.route_frame_var.get().strip()
            self._display_frame=self.map_frame;self.add_event('Map image loaded. Bounds use the configured coordinate frame.')
        except Exception as exc:messagebox.showerror('Map image',str(exc)+'\nImage backgrounds require Pillow.')

    def edit_bounds(self):
        frame=self.route_frame_var.get().strip()
        if not frame:messagebox.showerror('Map frame','Set a coordinate frame first.');return False
        value=simpledialog.askstring('Image calibration','Image edges: xmin,xmax,ymin,ymax (metres).\nRight = +X; top = +Y. Use an axis-aligned image.',initialvalue=','.join(map(str,self.image_bounds or self.map_bounds)))
        if value is None:return False
        try:
            bounds=tuple(map(float,value.split(',')))
            if len(bounds)!=4 or not all(math.isfinite(v) for v in bounds) or bounds[0]>=bounds[1] or bounds[2]>=bounds[3]:raise ValueError('Use four finite values with max > min.')
            self.image_bounds=self.map_bounds=bounds;self.map_frame=frame;return True
        except ValueError as exc:messagebox.showerror('Bounds',str(exc));return False

    def remove_image(self):self.map_image=self.map_photo=None;self.add_event('Map image removed.')

    def apply_frame(self):
        frame=self.route_frame_var.get().strip()
        if frame:self._display_frame=frame;self.add_event(f'Display frame: {frame}. No coordinate transform is applied.')

    def active_frame(self):return self._display_frame or self.route_frame

    def sample(self,ns,field):
        if not self.telemetry or self.telemetry.stop_event.is_set() or self.telemetry.process.poll() is not None:return None
        item=self.samples.get((ns,field))
        return item[1] if item and time.monotonic()-item[0]<=2 else None

    def pose_status(self,ns):
        item=self.samples.get((ns,'pose'))
        if self.sample(ns,'pose'):return 'Live'
        if not item:return 'No data'
        return f'Lost {max(0,time.monotonic()-item[0]):.1f}s'

    def clear_trails(self):
        self.trails.clear();self.trail_starts.clear()

    def select_from_table(self,event=None):
        selected=self.fleet.selection()
        if selected:self.select_vehicle(selected[0])

    def select_vehicle(self,ns):
        if ns not in self.namespaces:return
        self.selected.set(ns)
        if self.fleet.selection()!=(ns,):self.fleet.selection_set(ns)
        self.fleet.see(ns)

    def map_press(self,event):self._drag_origin=(event.x,event.y,self.map_bounds);self._dragged=False

    def map_drag(self,event):
        if not getattr(self,'_drag_origin',None) or not self._map_transform:return
        px,py,bounds=self._drag_origin;dx,dy=event.x-px,event.y-py
        if abs(dx)+abs(dy)>4:self._dragged=True;self.follow_var.set(False)
        scale=self._map_transform[0];xmin,xmax,ymin,ymax=bounds
        self.map_bounds=(xmin-dx/scale,xmax-dx/scale,ymin+dy/scale,ymax+dy/scale)

    def map_release(self,event):
        if not getattr(self,'_dragged',False):
            distances=[((x-event.x)**2+(y-event.y)**2,ns) for ns,(x,y) in self._pixel_vehicles.items()]
            if distances and min(distances)[0]<900:self.select_vehicle(min(distances)[1])
        self._drag_origin=None

    def zoom_map(self,factor,px=None,py=None):
        xmin,xmax,ymin,ymax=self.map_bounds
        if not .2<(xmax-xmin)*factor<1e7:return
        cx,cy=(xmin+xmax)/2,(ymin+ymax)/2
        if px is not None and self._map_transform:
            scale,ox,oy=self._map_transform;cx=xmin+(px-ox)/scale;cy=ymax-(py-oy)/scale
        self.map_bounds=(cx+(xmin-cx)*factor,cx+(xmax-cx)*factor,cy+(ymin-cy)*factor,cy+(ymax-cy)*factor)

    def fit_map(self):
        self.follow_var.set(False);frame=self.active_frame();points=[]
        if self.route_frame==frame:points.extend(p[:2] for route in self.routes.values() for p in route)
        for ns in self.namespaces:
            item=self.samples.get((ns,'pose'))
            if item and item[1]['frame']==frame:points.append((item[1]['x'],item[1]['y']))
        if not points:
            if self.image_bounds:self.map_bounds=self.image_bounds
            return
        xs,ys=zip(*points);margin=max(3,(max(xs)-min(xs))*.12,(max(ys)-min(ys))*.12)
        self.map_bounds=(min(xs)-margin,max(xs)+margin,min(ys)-margin,max(ys)+margin)

    def process_state(self,name):
        managed=self.process_manager.processes.get(name)
        if name in self.stopping and managed and managed.process.poll() is None:return 'Stopping'
        if managed and managed.process.poll() is None:
            if name=='Mission':return 'Running · errors' if name in self.failures else 'Running'
            if name=='Aerostack2' and all(self.sample(n,'pose') for n in self.namespaces):return 'Ready · fresh poses'
            if name=='Gazebo' and self.sample('__system__','clock') is not None:return 'Ready · clock ticking'
            if name in ('Gazebo','Aerostack2'):return 'Starting / awaiting data'
            return 'Running' if name not in self.failures else 'Running · check log'
        if name in self.finished:
            code=self.finished[name]
            if name in self.stopping:return 'Stopped'
            if code!=0:return f'Failed ({code})'
            return 'Exited (0)' if name in ('Gazebo','Aerostack2','GroundStation','Mission') else 'Finished'
        if name=='Aerostack2' and all(self.sample(n,'pose') for n in self.namespaces):return 'Ready · external stack'
        if name=='Gazebo' and self.sample('__system__','clock') is not None:return 'Ready · external clock'
        return 'Not started'

    def refresh_gcs(self):
        if self._closing:return
        self.handle_events()
        if self.telemetry:
            for key,item in self.telemetry.drain().items():
                self.samples[key]=item;ns,field=key
                if field=='pose':
                    p=item[1]
                    if not self._display_frame and p['frame']:self._display_frame=p['frame']
                    trail=self.trails.setdefault(ns,deque(maxlen=1500))
                    if trail and trail[-1][2]!=p['frame']:
                        trail.clear();self.trail_starts.pop(ns,None)
                    self.trail_starts.setdefault(ns,(p['x'],p['y'],p['frame']))
                    trail.append((p['x'],p['y'],p['frame']))
            self.telemetry.is_alive()
        now=time.monotonic()
        for name,managed in list(self.process_manager.processes.items()):
            code=managed.process.poll()
            if code is not None and name not in self.finished:
                self.finished[name]=code;self.add_event(f'{name} process exited ({code}).')
                if name=='Mission':self.mission_ended=now
                if name=='Planner' and code==0 and (self.route_source is not None or not self.routes):
                    self.load_mission_routes(quiet=True)
                if name=='StartLogging' and code!=0:self.logging_state='Start failed'
        if now-self._last_disk_check>1:
            self._last_disk_check=now;self.inspect_logging()
        fresh=sum(self.sample(ns,'pose') is not None for ns in self.namespaces)
        connected=bool(self.telemetry and not self.telemetry.stop_event.is_set() and self.telemetry.process.poll() is None)
        if not connected:link='Disconnected'
        elif fresh==len(self.namespaces):link=f'Live · {fresh}/{len(self.namespaces)} poses'
        elif any(k[1]=='pose' for k in self.samples):link=f'Telemetry lost / partial · {fresh}/{len(self.namespaces)}'
        else:link='Connected · waiting for poses'
        self.link_label.configure(text=link);self.connect_button.configure(state='disabled' if connected else 'normal')
        for ns in self.namespaces:
            live=self.sample(ns,'pose') is not None
            if ns in self._last_links and live!=self._last_links[ns]:self.add_event(f'{ns}: telemetry {"restored" if live else "lost"}.')
            self._last_links[ns]=live
            p=self.sample(ns,'pose');speed=self.sample(ns,'speed');battery=self.sample(ns,'battery');platform=self.sample(ns,'platform')
            pct=battery.get('percent',-1) if battery else -1
            bt=f'{pct*100:.0f}%' if math.isfinite(pct) and 0<=pct<=1 else (f"{battery['voltage']:.1f} V" if battery and math.isfinite(battery['voltage']) else '—')
            mode=self.platform_text(platform)
            self.fleet.item(ns,values=(ns,self.pose_status(ns),f"{p['z']:.1f}" if p else '—',f'{speed:.1f}' if speed is not None else '—',bt,mode))
        closest=None;known=0;pair_ids=[]
        try:
            warning,critical=self.separation_warning_var.get(),self.separation_critical_var.get()
            valid=math.isfinite(warning) and math.isfinite(critical) and 0<=critical<=warning
        except (tk.TclError,ValueError):valid=False
        for a,b in combinations(self.namespaces,2):
            key=a+'|'+b;pair_ids.append(key);pa,pb=self.sample(a,'pose'),self.sample(b,'pose')
            state,value='UNKNOWN','—'
            if valid and pa and pb and pa['frame'] and pa['frame']==pb['frame']:
                d=math.sqrt(sum((pa[k]-pb[k])**2 for k in ('x','y','z')));known+=1
                state='CRITICAL' if d<=critical else 'WARNING' if d<=warning else 'OK';value=f'{d:.2f}'
                if closest is None or d<closest[0]:closest=(d,a,b,state)
            elif not valid:state='INVALID LIMITS'
            elif pa and pb and pa['frame']!=pb['frame']:state='FRAME MISMATCH'
            if not self.separation.exists(key):self.separation.insert('','end',iid=key)
            self.separation.item(key,values=(f'{a} / {b}',value,state),tags=(state if state in ('OK','WARNING','CRITICAL') else 'UNKNOWN',))
            if self._last_pair_states.get(key)!=state and state in ('CRITICAL','WARNING'):self.add_event(f'{a} / {b}: {state.lower()} separation ({value} m).')
            self._last_pair_states[key]=state
        for key in self.separation.get_children():
            if key not in pair_ids:self.separation.delete(key)
        for name,button in self.step_buttons.items():
            running=self.process_manager.is_running(name);state=self.process_state(name)
            if name=='StartLogging' and self.logging_state!='Not started':state=self.logging_state
            self.step_labels[name].configure(text=state)
            blocked=running or (name=='Mission' and fresh!=len(self.namespaces)) or (name=='StartLogging' and self.logging_state not in ('Not started','Stopped'))
            button.configure(state='disabled' if blocked else 'normal',style='TButton')
        for name in ('Gazebo','Aerostack2','StartLogging','Mission'):
            if self.process_state(name)=='Not started' and str(self.step_buttons[name]['state'])!='disabled':
                self.step_buttons[name].configure(style='Next.TButton');break
        mission='Idle'
        if self.mission_started:
            mission=self.process_state('Mission')
            if mission=='Exited (0)':mission='Executor finished'
        self.summary_vars['MISSION'].set(mission)
        self.summary_vars['FLEET'].set(f'{fresh}/{len(self.namespaces)} fresh')
        self.summary_vars['LOGGING'].set(self.logging_state)
        elapsed=int((self.mission_ended or now)-self.mission_started) if self.mission_started else 0
        self.summary_vars['ELAPSED'].set(f'{elapsed//60:02}:{elapsed%60:02}')
        self.summary_vars['CLOSEST PAIR'].set((f'{closest[1]} / {closest[2]}\n{closest[0]:.2f} m · {closest[3]}' + (' (partial)' if known<len(pair_ids) else '')) if closest else ('N/A · one UAV' if not pair_ids else 'Unknown'))
        self.draw_map(self.namespaces);self.draw_attitude()
        self.after(150,self.refresh_gcs)

    @staticmethod
    def platform_text(value):
        if not isinstance(value,dict):return 'Unavailable'
        parts=[]
        if 'armed' in value:parts.append('Armed' if value['armed'] else 'Disarmed')
        if 'offboard' in value:parts.append('Offboard' if value['offboard'] else 'Not offboard')
        return ' / '.join(parts) or 'Unavailable'

    def draw_map(self,names):
        c=self.canvas;c.delete('all');width,height=max(1,c.winfo_width()),max(1,c.winfo_height())
        selected=self.sample(self.selected.get(),'pose');frame=self.active_frame()
        if self.follow_var.get() and selected and selected['frame']==frame:
            xmin,xmax,ymin,ymax=self.map_bounds;dx,dy=(xmax-xmin)/2,(ymax-ymin)/2
            self.map_bounds=(selected['x']-dx,selected['x']+dx,selected['y']-dy,selected['y']+dy)
        xmin,xmax,ymin,ymax=self.map_bounds;scale=min(width/(xmax-xmin),height/(ymax-ymin))
        ox,oy=(width-(xmax-xmin)*scale)/2,(height-(ymax-ymin)*scale)/2
        self._map_transform=(scale,ox,oy)
        def xy(x,y):return ox+(x-xmin)*scale,oy+(ymax-y)*scale
        # Crop into the current viewport before resizing, avoiding huge zoomed bitmaps.
        if self.map_image is not None and self.map_frame==frame and self.image_bounds:
            from PIL import ImageTk
            ix0,ix1,iy0,iy1=self.image_bounds
            x0,x1=max(xmin,ix0),min(xmax,ix1);y0,y1=max(ymin,iy0),min(ymax,iy1)
            if x0<x1 and y0<y1:
                key=(width,height,self.map_bounds,self.image_bounds,id(self.map_image))
                if getattr(self,'_image_cache',None)!=key:
                    iw,ih=self.map_image.size
                    crop=self.map_image.crop(((x0-ix0)/(ix1-ix0)*iw,(iy1-y1)/(iy1-iy0)*ih,(x1-ix0)/(ix1-ix0)*iw,(iy1-y0)/(iy1-iy0)*ih))
                    self.map_photo=ImageTk.PhotoImage(crop.resize((max(1,round((x1-x0)*scale)),max(1,round((y1-y0)*scale)))))
                    self._image_cache=key
                c.create_image(*xy(x0,y1),anchor='nw',image=self.map_photo)
        else:
            for i in range(11):
                x=xmin+(xmax-xmin)*i/10;y=ymin+(ymax-ymin)*i/10
                c.create_line(*xy(x,ymin),*xy(x,ymax),fill='#d1d1d1');c.create_line(*xy(xmin,y),*xy(xmax,y),fill='#d1d1d1')
        route_label='mission routes' if self.route_source else 'external routes'
        self.map_title.configure(text=f'MAP · {frame or "waiting for frame"}'+(f' · {route_label}' if self.routes else ''))
        self._pixel_vehicles={}
        for i,ns in enumerate(names):
            colour=self.COLORS[i%len(self.COLORS)];is_selected=ns==self.selected.get()
            if frame and self.route_frame==frame:
                points=self.routes.get(ns,[])
                if len(points)>1:c.create_line(*[v for p in points for v in xy(p[0],p[1])],fill=colour,dash=(5,5),width=3 if is_selected else 1)
                for j,p in enumerate(points):
                    x,y=xy(p[0],p[1]);c.create_oval(x-3,y-3,x+3,y+3,fill=colour,outline='')
                    if is_selected:c.create_text(x+7,y-7,text=str(j+1),anchor='w',fill='#111111')
            trail=[p for p in self.trails.get(ns,[]) if p[2]==frame and frame]
            if len(trail)>1:c.create_line(*[v for p in trail for v in xy(p[0],p[1])],fill=colour,width=3 if is_selected else 1)
            start=self.trail_starts.get(ns)
            if start and start[2]==frame:
                x,y=xy(start[0],start[1]);c.create_text(x-8,y-8,text='S',fill=colour)
            item=self.samples.get((ns,'pose'))
            if not item or not frame or item[1]['frame']!=frame:continue
            p=item[1];live=self.sample(ns,'pose') is not None;x,y=xy(p['x'],p['y']);self._pixel_vehicles[ns]=(x,y)
            colour=colour if live else '#999999';verts=[]
            for angle,radius in [(p['yaw'],13),(p['yaw']+2.5,9),(p['yaw']-2.5,9)]:verts.extend((x+radius*math.cos(angle),y-radius*math.sin(angle)))
            c.create_polygon(*verts,fill=colour,outline='#111111' if is_selected else colour,width=2)
            if is_selected:c.create_oval(x-19,y-19,x+19,y+19,outline='#333333',dash=(3,3))
            label=f"{ns} · {p['z']:.1f} m" if live else f'{ns} · last {time.monotonic()-item[0]:.1f}s ago'
            text=c.create_text(x+16,y-17,text=label,anchor='w',fill='#111111',font=('DejaVu Sans',9,'bold'))
            rect=c.create_rectangle(c.bbox(text),fill='#eeeeee',outline='');c.tag_lower(rect,text)
        c.create_text(8,height-12,anchor='w',text=f'+X →  +Y ↑   |   X {xmin:.1f}…{xmax:.1f} m',fill='#111111')
        if not any((ns,'pose') in self.samples for ns in names) and not self.routes:
            c.create_text(width/2,height/2,text='WAITING FOR TELEMETRY\nStart simulator and stack, then connect ROS.',justify='center',fill='#333333')

    def draw_attitude(self):
        c=self.attitude;c.delete('all');w,h=max(1,c.winfo_width()),max(1,c.winfo_height());ns=self.selected.get()
        p=self.sample(ns,'pose');speed=self.sample(ns,'speed');battery=self.sample(ns,'battery');platform=self.sample(ns,'platform');gps=self.sample(ns,'gps')
        bt='Unavailable'
        if battery:
            pct=battery.get('percent',-1);voltage=battery.get('voltage',float('nan'))
            bt=(f'{pct*100:.0f}% · ' if math.isfinite(pct) and 0<=pct<=1 else '')+(f'{voltage:.1f} V' if math.isfinite(voltage) else 'voltage unknown')
        details=[f'{ns} · {self.pose_status(ns)}',f"Height (Z): {p['z']:.2f} m" if p else 'Height (Z): —',f'Speed: {speed:.2f} m/s' if speed is not None else 'Speed: —',f'Battery: {bt}',self.platform_text(platform),f'GPS: {gps or "Unavailable"}']
        if p:details.extend([f"X / Y: {p['x']:.2f} / {p['y']:.2f} m",f"Frame: {p['frame'] or 'unknown'}"])
        self.details.configure(text='\n'.join(details))
        if not p:c.create_text(w/2,h/2,text='NO FRESH ATTITUDE',fill='#333333');return
        # Neutral horizon keeps black labels legible in the requested theme.
        c.create_rectangle(0,0,w,h,fill='#ededed',outline='');roll,pitch=p['roll'],p['pitch'];r=max(w,h)*4
        def transform(x,y):return w/2+x*math.cos(roll)+y*math.sin(roll),h/2+pitch*70-x*math.sin(roll)+y*math.cos(roll)
        c.create_polygon(*[v for pt in [(-r,0),(r,0),(r,r),(-r,r)] for v in transform(*pt)],fill='#c1c1c1',outline='')
        c.create_line(*transform(-r,0),*transform(r,0),fill='#444444',width=2)
        c.create_line(w/2-30,h/2,w/2-8,h/2,w/2,h/2+6,w/2+8,h/2,w/2+30,h/2,fill='#111111',width=3)
        c.create_text(w/2,13,text=f"Yaw {math.degrees(p['yaw']):.0f}°",fill='#111111')
        c.create_text(w/2,h-12,text=f'Roll {math.degrees(roll):.0f}°  Pitch {math.degrees(pitch):.0f}°',fill='#111111')

    def on_close(self):
        if self._closing:return
        self._closing=True;self._ros_close_deadline=time.monotonic()+5
        if self.telemetry:self.telemetry.stop()
        self.stop_all_async();self._finish_close()

    def _finish_close(self):
        alive=self.telemetry and self.telemetry.is_alive()
        if alive and time.monotonic()>self._ros_close_deadline:
            try:self.telemetry.process.kill()
            except ProcessLookupError:pass
        if alive or (self._closing_worker and self._closing_worker.is_alive()):self.after(100,self._finish_close)
        else:self.destroy()


if __name__ == '__main__':
    import sys
    import faulthandler
    faulthandler.enable(all_threads=True)
    if len(sys.argv) > 1 and sys.argv[1] == '--ros-telemetry-worker':
        run_ros_worker()
    else:
        app = GroundControlDashboard()
        app.mainloop()


