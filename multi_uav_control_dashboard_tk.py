#!/usr/bin/env python3

"""
Taj Foley
Multi-UAV Simulation Control Dashboard - Tkinter version V6
EGH490 Multi-UAV Path Planning

Run:
    cd ~/Documents/GitHub/MultiUAV_PathPlanning_Sim
    python3 multi_uav_control_dashboard_tk.py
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
                preexec_fn=os.setsid,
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
            command=lambda:
                self.log_text.delete(
                    "1.0",
                    "end"
                )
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


if __name__ == "__main__":

    app = Dashboard()
    app.mainloop()

