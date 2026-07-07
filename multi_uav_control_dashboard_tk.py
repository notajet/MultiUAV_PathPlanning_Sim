#!/usr/bin/env python3
"""
Multi-UAV Simulation Control Dashboard - Tkinter version
EGH490 Multi-UAV Path Planning

This version uses only Python's standard library, so it avoids pip, venv,
PySide6, and Qt dependency issues.

Run:
    cd ~/Documents/GitHub/MultiUAV_PathPlanning_Sim
    python3 multi_uav_control_dashboard_tk.py

The default commands are editable placeholders. Replace them with the exact
commands from the current multi-terminal workflow.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional


APP_TITLE = "Multi-UAV Simulation Control Dashboard"
CONFIG_FILE = Path.home() / ".multi_uav_dashboard_tk_config.json"


@dataclass
class ManagedProcess:
    name: str
    command: str
    process: subprocess.Popen


class ProcessManager:
    def __init__(self, log_callback):
        self.processes: Dict[str, ManagedProcess] = {}
        self.log = log_callback

    def is_running(self, name: str) -> bool:
        managed = self.processes.get(name)
        return bool(managed and managed.process.poll() is None)

    def start(self, name: str, command: str, cwd: Optional[str] = None) -> None:
        if self.is_running(name):
            self.log(name, f"Already running: {name}")
            return

        if not command.strip():
            self.log(name, "No command entered.")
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

        self.processes[name] = ManagedProcess(name, command, process)
        threading.Thread(target=self._stream_output, args=(name, process), daemon=True).start()

    def _stream_output(self, name: str, process: subprocess.Popen) -> None:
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
        managed = self.processes.get(name)
        if not managed or managed.process.poll() is not None:
            self.log(name, f"Not running: {name}")
            return

        self.log(name, f"Stopping {name}...")
        try:
            os.killpg(os.getpgid(managed.process.pid), signal.SIGINT)
            try:
                managed.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.log(name, "SIGINT timeout. Sending SIGTERM...")
                os.killpg(os.getpgid(managed.process.pid), signal.SIGTERM)
                try:
                    managed.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.log(name, "SIGTERM timeout. Sending SIGKILL...")
                    os.killpg(os.getpgid(managed.process.pid), signal.SIGKILL)
        except Exception as exc:
            self.log(name, f"Failed to stop process: {exc}")

    def stop_all(self) -> None:
        for name in list(self.processes.keys()):
            self.stop(name)


class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1200x800")

        self.process_manager = ProcessManager(self.append_log)

        self.project_dir_var = tk.StringVar(value=str(Path.home() / "Documents/GitHub/MultiUAV_PathPlanning_Sim"))
        self.mission_file_var = tk.StringVar(value=str(Path.home() / "Documents/GitHub/MultiUAV_PathPlanning_Sim/deckga_quicknav_output.pkl"))
        self.run_id_var = tk.StringVar(value=datetime.now().strftime("run_%Y%m%d_%H%M%S"))

        self.num_uavs_var = tk.IntVar(value=3)
        self.wind_speed_var = tk.DoubleVar(value=0.0)
        self.payload_mass_var = tk.DoubleVar(value=1.5)
        self.waypoint_noise_var = tk.DoubleVar(value=0.0)
        self.first_wp_wait_var = tk.DoubleVar(value=4.0)

        self.command_widgets: Dict[str, tk.Text] = {}

        self._build_ui()
        self.load_config(silent=True)
        self.after(1000, self.update_status)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        notebook.add(self._build_control_tab(notebook), text="Control")
        notebook.add(self._build_commands_tab(notebook), text="Commands")
        notebook.add(self._build_logs_tab(notebook), text="Logs")

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=8, pady=6)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(bottom, textvariable=self.status_var).pack(side="left", fill="x", expand=True)

        ttk.Button(bottom, text="Load Config", command=lambda: self.load_config(False)).pack(side="right", padx=4)
        ttk.Button(bottom, text="Save Config", command=self.save_config).pack(side="right", padx=4)
        ttk.Button(bottom, text="Stop All", command=self.process_manager.stop_all).pack(side="right", padx=4)

    def _build_control_tab(self, parent):
        frame = ttk.Frame(parent, padding=10)

        setup = ttk.LabelFrame(frame, text="Project / Run Setup", padding=10)
        setup.pack(fill="x", pady=6)

        self._entry_row(setup, "Project directory", self.project_dir_var, self.browse_project_dir, 0)
        self._entry_row(setup, "Mission .pkl file", self.mission_file_var, self.browse_mission_file, 1)

        ttk.Label(setup, text="Run ID").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(setup, textvariable=self.run_id_var).grid(row=2, column=1, sticky="ew", padx=4)
        ttk.Button(setup, text="New Run ID", command=self.new_run_id).grid(row=2, column=2, padx=4)
        setup.columnconfigure(1, weight=1)

        constraints = ttk.LabelFrame(frame, text="Simulation Parameters / Constraint Inputs", padding=10)
        constraints.pack(fill="x", pady=6)

        self._spin_row(constraints, "No. UAVs", self.num_uavs_var, 1, 20, 0, 0)
        self._spin_row(constraints, "Wind speed (m/s)", self.wind_speed_var, 0, 50, 0, 2, increment=0.1)
        self._spin_row(constraints, "Payload mass (kg)", self.payload_mass_var, 0, 20, 1, 0, increment=0.1)
        self._spin_row(constraints, "Waypoint noise (m)", self.waypoint_noise_var, 0, 100, 1, 2, increment=0.1)
        self._spin_row(constraints, "First waypoint wait (s)", self.first_wp_wait_var, 0, 60, 2, 0, increment=0.5)

        workflow = ttk.LabelFrame(frame, text="Run Workflow", padding=10)
        workflow.pack(fill="x", pady=6)

        buttons = [
            ("1. Start Gazebo / Project", "Gazebo"),
            ("2. Start Ground Station / RViz", "GroundStation"),
            ("3. Run Planner", "Planner"),
            ("4. Run Mission", "Mission"),
            ("5. Start Logging", "Logger"),
            ("6. Stop Logging", "StopLogger"),
            ("7. Analyse Run", "Analysis"),
        ]

        for idx, (label, name) in enumerate(buttons):
            row = idx // 2
            col = (idx % 2) * 2
            ttk.Button(workflow, text=label, command=lambda n=name: self.start_command(n)).grid(row=row, column=col, sticky="ew", padx=4, pady=4)
            ttk.Button(workflow, text=f"Stop {name}", command=lambda n=name: self.process_manager.stop(n)).grid(row=row, column=col + 1, sticky="ew", padx=4, pady=4)

        for col in range(4):
            workflow.columnconfigure(col, weight=1)

        return frame

    def _build_commands_tab(self, parent):
        outer = ttk.Frame(parent, padding=10)

        help_text = (
            "Edit these commands to match the exact commands you currently run in the five-terminal setup.\n"
            "Supported placeholders: {PROJECT_DIR}, {MISSION_FILE}, {RUN_ID}, {RUN_DIR}, "
            "{NUM_UAVS}, {WIND_SPEED}, {PAYLOAD_MASS}, {WAYPOINT_NOISE}, {FIRST_WP_WAIT}"
        )
        ttk.Label(outer, text=help_text, justify="left").pack(fill="x", pady=(0, 8))

        canvas = tk.Canvas(outer)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )

        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for name, command in self.default_commands().items():
            group = ttk.LabelFrame(scroll_frame, text=name, padding=6)
            group.pack(fill="x", expand=True, pady=6)

            text = tk.Text(group, height=5, wrap="none", font=("Monospace", 10))
            text.insert("1.0", command)
            text.pack(fill="x", expand=True)
            self.command_widgets[name] = text

        return outer

    def _build_logs_tab(self, parent):
        frame = ttk.Frame(parent, padding=10)

        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Button(top, text="Clear Log", command=lambda: self.log_text.delete("1.0", "end")).pack(side="left", padx=4)
        ttk.Button(top, text="Copy Log", command=self.copy_log).pack(side="left", padx=4)

        self.log_text = tk.Text(frame, wrap="none", font=("Monospace", 10), state="disabled")
        self.log_text.pack(fill="both", expand=True, pady=8)

        return frame

    def _entry_row(self, parent, label, var, browse_cmd, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=4)
        ttk.Button(parent, text="Browse", command=browse_cmd).grid(row=row, column=2, padx=4)

    def _spin_row(self, parent, label, var, low, high, row, col, increment=1):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", pady=4, padx=4)
        ttk.Spinbox(parent, textvariable=var, from_=low, to=high, increment=increment, width=12).grid(row=row, column=col + 1, sticky="w", pady=4, padx=4)

    def default_commands(self):
        return {
            "Gazebo": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "source /opt/ros/humble/share/aerostack2/local_setup.bash",
                "# Replace with your actual project launch command:",
                "cd aerostack_examples/project_gazebo",
                "./run_project.sh",
            ]),
            "GroundStation": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "source /opt/ros/humble/share/aerostack2/local_setup.bash",
                "# Replace with your actual RViz / ground station command:",
                "cd aerostack_examples/project_gazebo",
                "./run_ground_station.sh",
            ]),
            "Planner": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "# Replace with your actual DECK-GA / QuickNav planner command:",
                "python3 'DECK_GA & QuickNav.py'",
            ]),
            "Mission": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "source /opt/ros/humble/share/aerostack2/local_setup.bash",
                "mkdir -p {RUN_DIR}/logs",
                "python3 deckga_quicknav_ros2/deckga_as2_execute.py \\",
                "  --deckga_pkl {MISSION_FILE} \\",
                "  --log_dir {RUN_DIR}/logs \\",
                "  --first_wp_wait {FIRST_WP_WAIT}",
            ]),
            "Logger": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "mkdir -p {RUN_DIR}/logs",
                "bash scripts/start_pose_logging.sh {RUN_ID}",
            ]),
            "StopLogger": "\n".join([
                "cd {PROJECT_DIR}",
                "bash scripts/stop_pose_logging.sh {RUN_ID}",
            ]),
            "Analysis": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "python3 analyse_run.py --run_dir {RUN_DIR}",
            ]),
        }

    def context(self):
        project_dir = Path(self.project_dir_var.get()).expanduser()
        run_id = self.run_id_var.get().strip() or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = project_dir / "runs" / run_id

        return {
            "PROJECT_DIR": str(project_dir),
            "MISSION_FILE": str(Path(self.mission_file_var.get()).expanduser()),
            "RUN_ID": run_id,
            "RUN_DIR": str(run_dir),
            "NUM_UAVS": str(self.num_uavs_var.get()),
            "WIND_SPEED": str(self.wind_speed_var.get()),
            "PAYLOAD_MASS": str(self.payload_mass_var.get()),
            "WAYPOINT_NOISE": str(self.waypoint_noise_var.get()),
            "FIRST_WP_WAIT": str(self.first_wp_wait_var.get()),
        }

    def render_command(self, name):
        command = self.command_widgets[name].get("1.0", "end").strip()
        try:
            return command.format(**self.context())
        except KeyError as exc:
            missing = str(exc).strip("'")
            raise ValueError(f"Unknown placeholder {{{missing}}} in {name} command.") from exc

    def start_command(self, name):
        try:
            command = self.render_command(name)
        except ValueError as exc:
            messagebox.showwarning("Command placeholder error", str(exc))
            return

        self.process_manager.start(name, command, cwd=str(Path(self.project_dir_var.get()).expanduser()))

    def append_log(self, source, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] [{source}] {message}\n"

        def insert():
            self.log_text.configure(state="normal")
            self.log_text.insert("end", line)
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

        self.after(0, insert)

    def update_status(self):
        running = [name for name in self.command_widgets if self.process_manager.is_running(name)]
        self.status_var.set(" | ".join(f"{name}: running" for name in running) if running else "Ready")
        self.after(1000, self.update_status)

    def browse_project_dir(self):
        selected = filedialog.askdirectory(initialdir=self.project_dir_var.get())
        if selected:
            self.project_dir_var.set(selected)

    def browse_mission_file(self):
        selected = filedialog.askopenfilename(
            initialdir=self.project_dir_var.get(),
            filetypes=[("Mission files", "*.pkl"), ("All files", "*.*")],
        )
        if selected:
            self.mission_file_var.set(selected)

    def new_run_id(self):
        self.run_id_var.set(datetime.now().strftime("run_%Y%m%d_%H%M%S"))

    def save_config(self):
        data = {
            "project_dir": self.project_dir_var.get(),
            "mission_file": self.mission_file_var.get(),
            "run_id": self.run_id_var.get(),
            "num_uavs": self.num_uavs_var.get(),
            "wind_speed": self.wind_speed_var.get(),
            "payload_mass": self.payload_mass_var.get(),
            "waypoint_noise": self.waypoint_noise_var.get(),
            "first_wp_wait": self.first_wp_wait_var.get(),
            "commands": {name: text.get("1.0", "end").strip() for name, text in self.command_widgets.items()},
        }

        try:
            CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
            messagebox.showinfo("Saved", f"Config saved to:\n{CONFIG_FILE}")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))

    def load_config(self, silent=False):
        if not CONFIG_FILE.exists():
            if not silent:
                messagebox.showinfo("No config", f"No saved config found at:\n{CONFIG_FILE}")
            return

        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            self.project_dir_var.set(data.get("project_dir", self.project_dir_var.get()))
            self.mission_file_var.set(data.get("mission_file", self.mission_file_var.get()))
            self.run_id_var.set(data.get("run_id", self.run_id_var.get()))
            self.num_uavs_var.set(data.get("num_uavs", self.num_uavs_var.get()))
            self.wind_speed_var.set(data.get("wind_speed", self.wind_speed_var.get()))
            self.payload_mass_var.set(data.get("payload_mass", self.payload_mass_var.get()))
            self.waypoint_noise_var.set(data.get("waypoint_noise", self.waypoint_noise_var.get()))
            self.first_wp_wait_var.set(data.get("first_wp_wait", self.first_wp_wait_var.get()))

            for name, command in data.get("commands", {}).items():
                if name in self.command_widgets:
                    self.command_widgets[name].delete("1.0", "end")
                    self.command_widgets[name].insert("1.0", command)

            if not silent:
                messagebox.showinfo("Loaded", f"Config loaded from:\n{CONFIG_FILE}")
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))

    def copy_log(self):
        self.clipboard_clear()
        self.clipboard_append(self.log_text.get("1.0", "end"))

    def on_close(self):
        running = [name for name in self.command_widgets if self.process_manager.is_running(name)]
        if running:
            answer = messagebox.askyesno("Processes still running", "Stop all processes and exit?")
            if not answer:
                return
            self.process_manager.stop_all()

        self.destroy()


if __name__ == "__main__":
    app = Dashboard()
    app.mainloop()
