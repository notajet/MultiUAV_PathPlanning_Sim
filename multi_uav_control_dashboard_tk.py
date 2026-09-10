#!/usr/bin/env python3

"""
Taj Foley
Multi-UAV Simulation Control Dashboard - Tkinter version V7
EGH490 Multi-UAV Path Planning

Run:
    cd ~/Documents/GitHub/MultiUAV_PathPlanning_Sim
    source /opt/ros/humble/setup.bash
    source /opt/ros/humble/share/aerostack2/local_setup.bash
    python3 multi_uav_control_dashboard_tk_v7.py

V7 GCS:
    Connect ROS after starting the simulator/stack. Topic settings can be
    changed to match `ros2 topic list -t`; reconnect after editing.
    Pose: geometry_msgs/PoseStamped; speed: geometry_msgs/TwistStamped;
    battery: sensor_msgs/BatteryState; GPS: sensor_msgs/NavSatFix.
    Missing data displays as unavailable; samples expire after two seconds
    without reception. No ROS installation is needed to open the GUI.
    The attitude display uses ROS quaternion orientation (yaw about +Z).
    Map +X points right; +Y points up. Frame Z is not necessarily AGL altitude.

    Optional background images require Pillow: sudo apt install python3-pil.imagetk
    Load an axis-aligned image and enter its local-coordinate edge bounds
    and ROS frame. This is manual calibration, not geographic georeferencing.

    Load routes accepts JSON, for example:
    {"frame_id":"earth","routes":{"drone0":[[0,0,2],[10,5,2]],
                                 "drone1":[[0,10,3],[10,15,3]]}}
    Export planner routes in this schema. The existing mission .pkl continues
    to drive mission execution; it is not automatically decoded for display.

    RTK fix type is not inferred from NavSatFix. No QGC window is embedded.
    Separation is a monitoring display, not an avoidance controller.
    Original simulation commands and process controls are retained.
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


APP_TITLE = "Multi-UAV Simulation Control Dashboard V5"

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


class RosTelemetry:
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
                fields = [f'{key}={getattr(msg, key)}' for key in
                          ('armed', 'offboard', 'state', 'status', 'mode') if hasattr(msg, key)]
                value = ' | '.join(fields) or 'Received; unsupported status fields'
            self.emit(ns, field, value)
        except (AttributeError, TypeError, ValueError):
            pass


class GroundControlDashboard(Dashboard):
    COLORS = ['#43d9e6', '#ffb454', '#bb93ff', '#65dc96', '#ff728b']

    def __init__(self):
        self.telemetry = None
        self.samples, self.trails, self.routes = {}, {}, {}
        self.route_frame = ''
        self.map_bounds = (-50., 50., -50., 50.)
        self.map_image = self.map_photo = None
        self.map_frame = ""
        self.templates = {'pose': '/{ns}/self_localization/pose',
                          'speed': '/{ns}/self_localization/twist',
                          'battery': '/{ns}/sensor_measurements/battery',
                          'gps': '/{ns}/sensor_measurements/gps',
                          'platform': '/{ns}/platform/info'}
        super().__init__()
        self.title('Multi-UAV Ground Control • V7')
        self.configure(background='#dedede')
        self.geometry('1440x940')
        self.minsize(1050, 760)
        self.after(100, self.refresh_gcs)

    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.', background='#dedede', foreground='#111111', font=('DejaVu Sans', 10))
        style.configure('TNotebook.Tab', padding=(18, 9), background='#cccccc', foreground='#111111')
        style.map('TNotebook.Tab', background=[('selected', '#eeeeee')], foreground=[('selected', '#111111')])
        style.configure('TCombobox', fieldbackground='#eeeeee', foreground='#111111')
        style.map('TCombobox', fieldbackground=[('readonly', '#eeeeee')], foreground=[('readonly', '#111111')])
        style.configure('TButton', padding=(9, 6), background='#dedede', foreground='#111111')
        style.map('TButton', background=[('active', '#c4c4c4')])
        style.configure('TEntry', fieldbackground='#eeeeee')
        style.configure('TSpinbox', fieldbackground='#eeeeee')
        style.configure('Treeview', background='#f2f2f2', fieldbackground='#f2f2f2', rowheight=28)
        style.configure('Treeview.Heading', background='#eeeeee')
        super()._build_ui()
        self.notebook = next(w for w in self.winfo_children() if isinstance(w, ttk.Notebook))
        self.gcs = self.build_gcs(self.notebook)
        self.notebook.insert(0, self.gcs, text='Mission / GCS')
        self.notebook.select(self.gcs)

    def build_gcs(self, parent):
        frame = ttk.Frame(parent, padding=12)
        header = ttk.Frame(frame)
        header.pack(fill='x', pady=(0, 10))
        ttk.Label(header, text='MULTI-UAV  /  MISSION CONTROL', font=('DejaVu Sans', 17, 'bold')).pack(side='left')
        self.link_label = ttk.Label(header, text='DISCONNECTED', foreground='#111111')
        self.link_label.pack(side='right')
        toolbar = ttk.Frame(frame)
        toolbar.pack(fill='x', pady=(0, 10))
        self.names_var = tk.StringVar(value='drone0,drone1,drone2')
        ttk.Label(toolbar, text='Namespaces').pack(side='left')
        ttk.Entry(toolbar, textvariable=self.names_var, width=27).pack(side='left', padx=6)
        for text, cmd in [('Connect ROS', self.connect_ros), ('Disconnect', self.disconnect_ros),
                          ('Topic settings', self.edit_topics), ('Load routes', self.load_routes),
                          ('Map image', self.load_map), ('Map bounds', self.edit_bounds)]:
            ttk.Button(toolbar, text=text, command=cmd).pack(side='left', padx=3)
        body = ttk.Panedwindow(frame, orient='horizontal')
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body, padding=(0, 0, 10, 0))
        body.add(left, weight=1)
        ttk.Label(left, text='SIMULATION WORKFLOW', font=('DejaVu Sans', 11, 'bold')).pack(anchor='w', pady=8)
        for text, name in [('1  Gazebo', 'Gazebo'), ('2  Aerostack2', 'Aerostack2'),
                           ('3  RViz / Ground station', 'GroundStation'), ('4  Plan routes', 'Planner'),
                           ('5  Start logging', 'StartLogging'), ('6  Run mission', 'Mission'),
                           ('7  Stop logging', 'StopLogging'), ('8  Analyse run', 'Analysis')]:
            ttk.Button(left, text=text, command=lambda n=name: self.start_command(n)).pack(fill='x', pady=3)
        ttk.Label(left, text='Setup and editable commands\nremain in the other tabs.', foreground='#222222').pack(anchor='w', pady=15)
        ttk.Label(left, text='Stopping a process is not\na vehicle land command.', foreground='#111111').pack(anchor='w')
        center = ttk.Frame(body)
        body.add(center, weight=5)
        self.map_title = ttk.Label(center, text='LOCAL POSITION MAP  •  waiting for pose frame')
        self.map_title.pack(anchor='w', pady=(8, 6))
        self.canvas = tk.Canvas(center, background='#e5e5e5', highlightthickness=0, width=600, height=390)
        self.canvas.pack(fill='both', expand=True)
        row = ttk.Frame(center)
        row.pack(fill='x')
        ttk.Button(row, text='Fit vehicles / routes', command=self.fit_map).pack(side='left', pady=5)
        ttk.Button(row, text='Clear trails', command=self.trails.clear).pack(side='left', padx=5)
        ttk.Label(row, text='Solid: flown   •   Dashed: planned').pack(side='right')
        right = ttk.Frame(body, padding=(12, 0, 0, 0))
        body.add(right, weight=2)
        ttk.Label(right, text='SELECTED VEHICLE', font=('DejaVu Sans', 11, 'bold')).pack(anchor='w', pady=8)
        self.selected = tk.StringVar(value='drone0')
        self.selector = ttk.Combobox(right, textvariable=self.selected, values=['drone0','drone1','drone2'], state='readonly', width=27)
        self.selector.pack(fill='x')
        self.attitude = tk.Canvas(right, width=245, height=170, background='#e5e5e5', highlightthickness=0)
        self.attitude.pack(fill='x', pady=10)
        self.details = ttk.Label(right, text='Waiting for telemetry', justify='left', wraplength=270)
        self.details.pack(anchor='w')
        ttk.Label(right, text='Monitor only: no automatic\navoidance or failsafe commands.', foreground='#222222').pack(anchor='w', pady=15)
        ttk.Label(frame, text='FLEET TELEMETRY', font=('DejaVu Sans', 11, 'bold')).pack(anchor='w', pady=(12, 4))
        cols = ('vehicle','link','frame','x','y','z','speed','battery','gps')
        self.fleet = ttk.Treeview(frame, columns=cols, show='headings', height=3)
        for col in cols:
            self.fleet.heading(col, text=col.upper())
            self.fleet.column(col, width=105, minwidth=55, anchor='center')
        self.fleet.column('gps', width=170)
        self.fleet.pack(fill='x')
        ttk.Label(frame, text='PAIRWISE SEPARATION  •  3D distance, common pose frame required').pack(anchor='w', pady=(10,4))
        self.separation = ttk.Treeview(frame, columns=('pair','distance','state'), show='headings', height=3)
        for col in ('pair','distance','state'):
            self.separation.heading(col, text=col.upper())
        for tag, color in [('CRITICAL','#ff728b'),('WARNING','#ffb454'),('OK','#65dc96'),('UNKNOWN','#222222')]:
            self.separation.tag_configure(tag, foreground='#111111')
        self.separation.pack(fill='x')
        return frame

    def connect_ros(self):
        if self.telemetry and self.telemetry.thread.is_alive():
            messagebox.showinfo('Telemetry', 'Disconnect the current connection first.')
            return
        names = [s.strip().strip('/') for s in self.names_var.get().split(',') if s.strip().strip('/')]
        if not names or len(set(names)) != len(names):
            messagebox.showerror('Namespaces', 'Enter unique namespaces separated by commas.')
            return
        self.samples.clear()
        self.trails.clear()
        self.selector.configure(values=names)
        self.selected.set(names[0])
        self.telemetry = RosTelemetry(names, self.templates.copy(), self.enqueue_log)

    def disconnect_ros(self):
        if self.telemetry:
            self.telemetry.stop_event.set()
        self.samples.clear()
        self.link_label.configure(text='DISCONNECTED')

    def edit_topics(self):
        win = tk.Toplevel(self)
        win.title('ROS topic templates • reconnect to apply')
        entries = {}
        for i, (field, value) in enumerate(self.templates.items()):
            ttk.Label(win, text=field).grid(row=i, column=0, padx=8, pady=7)
            var = tk.StringVar(value=value)
            entries[field] = var
            ttk.Entry(win, textvariable=var, width=58).grid(row=i, column=1, padx=8)
        def save():
            self.templates = {key: var.get().strip() for key, var in entries.items()}
            win.destroy()
        ttk.Label(win, text='{ns} is replaced by each namespace. Reconnect after saving.').grid(row=5,column=0,columnspan=2,padx=8,pady=8)
        ttk.Button(win, text='Save', command=save).grid(row=6, column=1, pady=8)

    def load_routes(self):
        path = filedialog.askopenfilename(filetypes=[('Route JSON', '*.json')])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text())
            frame = data['frame_id']
            if not isinstance(frame, str) or not frame:
                raise ValueError('A non-empty frame_id is required.')
            routes = data['routes']
            if not isinstance(routes, dict):
                raise ValueError('routes must map namespaces to lists of [x,y,z].')
            clean = {}
            for ns, points in routes.items():
                clean[ns] = []
                for point in points:
                    if len(point) != 3 or not all(math.isfinite(float(v)) for v in point):
                        raise ValueError('Every waypoint must contain finite x, y, z coordinates.')
                    clean[ns].append(tuple(float(v) for v in point))
            self.routes, self.route_frame = clean, frame
            self.fit_map()
        except Exception as exc:
            messagebox.showerror('Route JSON', str(exc) + '\nExpected: {"frame_id":"earth","routes":{"drone0":[[0,0,2],[5,5,2]]}}')

    def load_map(self):
        path = filedialog.askopenfilename(filetypes=[('Map image', '*.png *.jpg *.jpeg')])
        if not path:
            return
        try:
            from PIL import Image
            image = Image.open(path)
            image.load()
            if self.edit_bounds():
                frame = simpledialog.askstring('Map frame', 'ROS frame for these image bounds:', initialvalue=self.active_frame() or 'earth')
                if not frame or not frame.strip():
                    return
                self.map_frame = frame.strip()
                self.map_image = image.convert('RGB')
                self._image_cache = None
        except Exception as exc:
            messagebox.showerror('Map image', f'{exc}\nPillow is required for image backgrounds.')

    def edit_bounds(self):
        answer = simpledialog.askstring('Map coordinates',
            'Image edges in the SAME local pose frame: xmin,xmax,ymin,ymax (metres).\nImage top = +Y, right = +X. Use an aligned image.',
            initialvalue=','.join(str(v) for v in self.map_bounds))
        if answer is None:
            return False
        try:
            bounds = tuple(float(v) for v in answer.split(','))
            if len(bounds) != 4 or not all(math.isfinite(v) for v in bounds) or bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
                raise ValueError('Use four finite values with maximum greater than minimum.')
            self.map_bounds = bounds
            self._image_cache = None
            return True
        except ValueError as exc:
            messagebox.showerror('Map bounds', str(exc))
            return False

    def sample(self, ns, field):
        item = self.samples.get((ns, field))
        return item[1] if item and time.monotonic() - item[0] <= 2.0 else None

    def active_frame(self):
        p = self.sample(self.selected.get(), 'pose')
        return p['frame'] if p else self.route_frame

    def fit_map(self):
        if self.map_image is not None:
            messagebox.showinfo('Map bounds', 'Image bounds remain fixed. Use Map bounds to recalibrate.')
            return
        frame = self.active_frame()
        points = [p for route in self.routes.values() for p in route] if self.route_frame == frame else []
        for (ns, field), (_, p) in self.samples.items():
            if field == 'pose' and p['frame'] == frame:
                points.append((p['x'], p['y']))
        if points:
            xs, ys = zip(*[(p[0],p[1]) for p in points])
            margin = max(5, (max(xs)-min(xs))*0.1, (max(ys)-min(ys))*0.1)
            self.map_bounds = (min(xs)-margin,max(xs)+margin,min(ys)-margin,max(ys)+margin)

    def refresh_gcs(self):
        if self._closing:
            return
        if self.telemetry and not self.telemetry.stop_event.is_set():
            for key, item in self.telemetry.drain().items():
                self.samples[key] = item
                ns, field = key
                if field == 'pose':
                    p = item[1]
                    trail = self.trails.setdefault(ns, deque(maxlen=1500))
                    if trail and trail[-1][2] != p['frame']:
                        trail.clear()
                    trail.append((p['x'],p['y'],p['frame']))
        names = list(self.selector['values'])
        fresh = sum(self.sample(ns,'pose') is not None for ns in names)
        running = self.telemetry and self.telemetry.thread.is_alive() and not self.telemetry.stop_event.is_set()
        self.link_label.configure(text=f'ROS  •  {fresh}/{len(names)} fresh poses' if running else 'DISCONNECTED',
                                  foreground='#111111')
        self.fleet.delete(*self.fleet.get_children())
        for ns in names:
            p, speed, battery, gps = (self.sample(ns,f) for f in ('pose','speed','battery','gps'))
            battery_text = '—'
            if battery:
                pct = battery['percent']
                if math.isfinite(pct) and 0 <= pct <= 1:
                    battery_text = f'{pct*100:.0f}%'
                elif math.isfinite(battery['voltage']):
                    battery_text = f"{battery['voltage']:.1f} V"
            self.fleet.insert('', 'end', values=(ns, 'LIVE' if p else 'STALE / NO DATA', p['frame'] if p else '—',
                *[f'{p[k]:.1f}' if p else '—' for k in ('x','y','z')], f'{speed:.1f} m/s' if speed is not None else '—', battery_text, gps or '—'))
        self.separation.delete(*self.separation.get_children())
        try:
            warning, critical = self.separation_warning_var.get(), self.separation_critical_var.get()
            valid = math.isfinite(warning) and math.isfinite(critical) and 0 <= critical <= warning
        except (tk.TclError, ValueError):
            valid = False
        for a,b in combinations(names,2):
            pa,pb = self.sample(a,'pose'),self.sample(b,'pose')
            state, distance = 'UNKNOWN', 'No fresh common-frame poses'
            if not valid:
                distance = 'Invalid separation thresholds'
            elif pa and pb and pa['frame'] and pa['frame']==pb['frame']:
                d = math.sqrt(sum((pa[k]-pb[k])**2 for k in ('x','y','z')))
                distance = f'{d:.2f} m'
                state = 'CRITICAL' if d <= critical else 'WARNING' if d <= warning else 'OK'
            self.separation.insert('', 'end', values=(f'{a} ↔ {b}', distance, state), tags=(state,))
        self.draw_map(names)
        self.draw_attitude()
        self.after(150, self.refresh_gcs)

    def draw_map(self, names):
        c = self.canvas
        c.delete('all')
        width, height = max(c.winfo_width(), 1), max(c.winfo_height(), 1)
        xmin,xmax,ymin,ymax = self.map_bounds
        scale = min(width/(xmax-xmin),height/(ymax-ymin))
        ox,oy = (width-(xmax-xmin)*scale)/2,(height-(ymax-ymin)*scale)/2
        def xy(x,y):
            return ox+(x-xmin)*scale,oy+(ymax-y)*scale
        frame = self.active_frame()
        if self.map_image is not None and self.map_frame == frame:
            from PIL import ImageTk
            size = (max(1,round((xmax-xmin)*scale)),max(1,round((ymax-ymin)*scale)))
            if getattr(self,'_image_cache',None) != size:
                self.map_photo = ImageTk.PhotoImage(self.map_image.resize(size))
                self._image_cache = size
            c.create_image(ox,oy,anchor='nw',image=self.map_photo)
        else:
            for i in range(11):
                x = xmin+(xmax-xmin)*i/10
                y = ymin+(ymax-ymin)*i/10
                c.create_line(*xy(x,ymin),*xy(x,ymax),fill='#c3c3c3')
                c.create_line(*xy(xmin,y),*xy(xmax,y),fill='#c3c3c3')
            c.create_text(12,height-16,anchor='w',text=f'X {xmin:.0f}…{xmax:.0f} m   |   Y {ymin:.0f}…{ymax:.0f} m',fill='#222222')
        frame = self.active_frame()
        self.map_title.configure(text=f'LOCAL POSITION MAP  •  frame: {frame or "unknown"}  •  +Y ↑ / +X →')
        for i,ns in enumerate(dict.fromkeys(names+list(self.routes))):
            color = self.COLORS[i%len(self.COLORS)]
            if frame and frame == self.route_frame:
                route = self.routes.get(ns,[])
                if len(route)>1:
                    c.create_line(*[v for p in route for v in xy(p[0],p[1])],fill=color,dash=(5,5),width=2)
            trail = self.trails.get(ns,[])
            points = [xy(p[0],p[1]) for p in trail if p[2] == frame and frame]
            if len(points)>1:
                c.create_line(*[v for p in points for v in p],fill=color,width=2)
            p = self.sample(ns,'pose')
            if not p or not frame or p['frame'] != frame:
                continue
            x,y=xy(p['x'],p['y'])
            theta=p['yaw']
            verts=[]
            for angle,radius in [(theta,14),(theta+2.5,10),(theta-2.5,10)]:
                verts.extend((x+radius*math.cos(angle),y-radius*math.sin(angle)))
            c.create_polygon(*verts,fill=color,outline='#ffffff')
            c.create_text(x+16,y-15,anchor='w',text=f"{ns}  {p['z']:.1f} m",fill='#111111',font=('DejaVu Sans',10,'bold'))
        if not frame:
            c.create_text(width/2,height/2,text='WAITING FOR TELEMETRY\nConnect ROS to show vehicle positions',fill='#222222',justify='center')

    def draw_attitude(self):
        c=self.attitude
        c.delete('all')
        w,h=max(1,c.winfo_width()),max(1,c.winfo_height())
        ns=self.selected.get()
        p=self.sample(ns,'pose')
        if not p:
            c.create_text(w/2,h/2,text='NO FRESH ATTITUDE',fill='#222222')
            self.details.configure(text=f'{ns}\nWaiting for fresh pose data.\nRTK status: unavailable')
            return
        # Roll rotates the horizon; pitch moves it vertically.
        c.create_rectangle(0,0,w,h,fill='#285877',outline='')
        roll,pitch=p['roll'],p['pitch']
        def transform(x,y):
            return w/2+x*math.cos(roll)+y*math.sin(roll), h/2+pitch*90-x*math.sin(roll)+y*math.cos(roll)
        r=max(w,h)*4
        c.create_polygon(*[v for pt in [(-r,0),(r,0),(r,r),(-r,r)] for v in transform(*pt)],fill='#776248',outline='')
        c.create_line(*transform(-r,0),*transform(r,0),fill='white',width=2)
        c.create_line(w/2-35,h/2,w/2-8,h/2,w/2,h/2+6,w/2+8,h/2,w/2+35,h/2,fill='#ffdd6c',width=3)
        c.create_text(w/2,16,text=f"Yaw {math.degrees(p['yaw']):.0f}°",fill='#111111')
        c.create_text(w/2,h-14,text=f"Roll {math.degrees(roll):.0f}°   Pitch {math.degrees(pitch):.0f}°",fill='#111111')
        platform=self.sample(ns,'platform') or 'Unavailable'
        self.details.configure(text=f"{ns}\nHeight (frame Z): {p['z']:.2f} m\nFrame: {p['frame'] or 'unknown'}\nPlatform: {platform}\nRTK status: unavailable")

    def on_close(self):
        if self.telemetry:
            self.telemetry.stop_event.set()
        super().on_close()


if __name__ == '__main__':
    app = GroundControlDashboard()
    app.mainloop()

