#!/usr/bin/env python3
"""
Multi-UAV Simulation Control Dashboard
EGH490 Multi-UAV Path Planning

Purpose:
    A lightweight PySide6 dashboard for launching and monitoring the existing
    ROS 2 / Aerostack2 / Gazebo / DECK-GA workflow from one window instead of
    manually managing several terminals.

Install:
    pip3 install PySide6

Run:
    python3 multi_uav_control_dashboard.py

Notes:
    - The default commands are intentionally editable because project paths and
      launch scripts can vary between machines.
    - Commands support placeholders:
        {PROJECT_DIR}
        {MISSION_FILE}
        {RUN_ID}
        {RUN_DIR}
        {NUM_UAVS}
        {WIND_SPEED}
        {PAYLOAD_MASS}
        {WAYPOINT_NOISE}
        {FIRST_WP_WAIT}
    - Each command is executed through: /bin/bash -lc "<command>"
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QDoubleSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


APP_TITLE = "Multi-UAV Simulation Control Dashboard"
CONFIG_FILE = Path.home() / ".multi_uav_dashboard_config.json"


@dataclass
class ManagedProcess:
    name: str
    command: str
    process: subprocess.Popen


class ProcessManager:
    """Starts/stops long-running commands and streams output into the GUI."""

    def __init__(self, log_callback):
        self._processes: Dict[str, ManagedProcess] = {}
        self._log = log_callback

    def is_running(self, name: str) -> bool:
        proc = self._processes.get(name)
        return bool(proc and proc.process.poll() is None)

    def start(self, name: str, command: str, cwd: Optional[str] = None) -> None:
        if self.is_running(name):
            self._log(name, f"Already running: {name}")
            return

        if not command.strip():
            self._log(name, "No command entered.")
            return

        self._log(name, f"$ {command}")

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
            self._log(name, f"Failed to start process: {exc}")
            return

        self._processes[name] = ManagedProcess(name=name, command=command, process=process)

        thread = threading.Thread(
            target=self._stream_output,
            args=(name, process),
            daemon=True,
        )
        thread.start()

    def _stream_output(self, name: str, process: subprocess.Popen) -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                self._log(name, line.rstrip())
        except Exception as exc:
            self._log(name, f"Output stream error: {exc}")

        return_code = process.poll()
        if return_code is None:
            return_code = process.wait()

        self._log(name, f"Process exited with code {return_code}")

    def stop(self, name: str) -> None:
        managed = self._processes.get(name)
        if not managed or managed.process.poll() is not None:
            self._log(name, f"Not running: {name}")
            return

        self._log(name, f"Stopping {name}...")
        try:
            os.killpg(os.getpgid(managed.process.pid), signal.SIGINT)
            try:
                managed.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self._log(name, "SIGINT timeout. Sending SIGTERM...")
                os.killpg(os.getpgid(managed.process.pid), signal.SIGTERM)
                try:
                    managed.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._log(name, "SIGTERM timeout. Sending SIGKILL...")
                    os.killpg(os.getpgid(managed.process.pid), signal.SIGKILL)
        except Exception as exc:
            self._log(name, f"Failed to stop process: {exc}")

    def stop_all(self) -> None:
        for name in list(self._processes.keys()):
            self.stop(name)

    def status_snapshot(self) -> Dict[str, bool]:
        return {name: self.is_running(name) for name in self._processes}


class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(APP_TITLE)
        self.resize(1200, 800)

        self.process_manager = ProcessManager(self.append_log)

        self.project_dir = QLineEdit(str(Path.home() / "Documents/GitHub/MultiUAV_PathPlanning_Sim"))
        self.mission_file = QLineEdit(str(Path.home() / "Documents/GitHub/MultiUAV_PathPlanning_Sim/deckga_quicknav_output.pkl"))
        self.run_id = QLineEdit(datetime.now().strftime("run_%Y%m%d_%H%M%S"))

        self.num_uavs = QSpinBox()
        self.num_uavs.setRange(1, 20)
        self.num_uavs.setValue(3)

        self.wind_speed = QDoubleSpinBox()
        self.wind_speed.setRange(0.0, 50.0)
        self.wind_speed.setDecimals(2)
        self.wind_speed.setSingleStep(0.1)
        self.wind_speed.setValue(0.0)

        self.payload_mass = QDoubleSpinBox()
        self.payload_mass.setRange(0.0, 20.0)
        self.payload_mass.setDecimals(2)
        self.payload_mass.setSingleStep(0.1)
        self.payload_mass.setValue(1.50)

        self.waypoint_noise = QDoubleSpinBox()
        self.waypoint_noise.setRange(0.0, 100.0)
        self.waypoint_noise.setDecimals(2)
        self.waypoint_noise.setSingleStep(0.1)
        self.waypoint_noise.setValue(0.0)

        self.first_wp_wait = QDoubleSpinBox()
        self.first_wp_wait.setRange(0.0, 60.0)
        self.first_wp_wait.setDecimals(1)
        self.first_wp_wait.setSingleStep(0.5)
        self.first_wp_wait.setValue(4.0)

        self.command_inputs: Dict[str, QPlainTextEdit] = {}
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log_output.setFont(QFont("Monospace", 10))

        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self._build_ui()
        self.load_config(silent=True)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)
        self.timer.start(1000)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        tabs = QTabWidget()
        tabs.addTab(self._build_control_tab(), "Control")
        tabs.addTab(self._build_command_tab(), "Commands")
        tabs.addTab(self._build_log_tab(), "Logs")
        root.addWidget(tabs)

        bottom = QHBoxLayout()
        bottom.addWidget(self.status_label)
        save_button = QPushButton("Save Config")
        save_button.clicked.connect(self.save_config)
        load_button = QPushButton("Load Config")
        load_button.clicked.connect(lambda: self.load_config(silent=False))
        stop_all_button = QPushButton("Stop All")
        stop_all_button.clicked.connect(self.process_manager.stop_all)
        bottom.addWidget(load_button)
        bottom.addWidget(save_button)
        bottom.addWidget(stop_all_button)
        root.addLayout(bottom)

        self.setCentralWidget(central)

    def _build_control_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        setup_group = QGroupBox("Project / Run Setup")
        setup_form = QFormLayout(setup_group)

        project_row = QHBoxLayout()
        project_row.addWidget(self.project_dir)
        browse_project = QPushButton("Browse")
        browse_project.clicked.connect(self.browse_project_dir)
        project_row.addWidget(browse_project)
        setup_form.addRow("Project directory", project_row)

        mission_row = QHBoxLayout()
        mission_row.addWidget(self.mission_file)
        browse_mission = QPushButton("Browse")
        browse_mission.clicked.connect(self.browse_mission_file)
        mission_row.addWidget(browse_mission)
        setup_form.addRow("Mission .pkl file", mission_row)

        run_row = QHBoxLayout()
        run_row.addWidget(self.run_id)
        new_run_button = QPushButton("New Run ID")
        new_run_button.clicked.connect(self.new_run_id)
        run_row.addWidget(new_run_button)
        setup_form.addRow("Run ID", run_row)

        layout.addWidget(setup_group)

        constraints_group = QGroupBox("Simulation Parameters / Constraint Inputs")
        constraints_layout = QGridLayout(constraints_group)
        constraints_layout.addWidget(QLabel("No. UAVs"), 0, 0)
        constraints_layout.addWidget(self.num_uavs, 0, 1)
        constraints_layout.addWidget(QLabel("Wind speed (m/s)"), 0, 2)
        constraints_layout.addWidget(self.wind_speed, 0, 3)
        constraints_layout.addWidget(QLabel("Payload mass (kg)"), 1, 0)
        constraints_layout.addWidget(self.payload_mass, 1, 1)
        constraints_layout.addWidget(QLabel("Waypoint noise (m)"), 1, 2)
        constraints_layout.addWidget(self.waypoint_noise, 1, 3)
        constraints_layout.addWidget(QLabel("First waypoint wait (s)"), 2, 0)
        constraints_layout.addWidget(self.first_wp_wait, 2, 1)
        layout.addWidget(constraints_group)

        button_group = QGroupBox("Run Workflow")
        button_layout = QGridLayout(button_group)

        buttons = [
            ("1. Start Gazebo / Project", "Gazebo"),
            ("2. Start Ground Station / RViz", "GroundStation"),
            ("3. Run Planner", "Planner"),
            ("4. Run Mission", "Mission"),
            ("5. Start Logging", "Logger"),
            ("6. Stop Logging", "StopLogger"),
            ("7. Analyse Run", "Analysis"),
        ]

        for idx, (label, proc_name) in enumerate(buttons):
            start_btn = QPushButton(label)
            start_btn.clicked.connect(lambda checked=False, name=proc_name: self.start_command(name))
            stop_btn = QPushButton(f"Stop {proc_name}")
            stop_btn.clicked.connect(lambda checked=False, name=proc_name: self.process_manager.stop(name))
            row = idx // 2
            col = (idx % 2) * 2
            button_layout.addWidget(start_btn, row, col)
            button_layout.addWidget(stop_btn, row, col + 1)

        layout.addWidget(button_group)
        layout.addStretch()
        return tab

    def _build_command_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        info = QLabel(
            "Edit these commands to match the exact commands you currently run in the five-terminal setup. "
            "Placeholders like {PROJECT_DIR}, {RUN_ID}, {RUN_DIR}, and {MISSION_FILE} are replaced automatically."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        default_commands = self.default_commands()

        for name, command in default_commands.items():
            group = QGroupBox(name)
            group_layout = QVBoxLayout(group)
            editor = QPlainTextEdit()
            editor.setPlainText(command)
            editor.setMinimumHeight(80)
            editor.setFont(QFont("Monospace", 10))
            self.command_inputs[name] = editor
            group_layout.addWidget(editor)
            layout.addWidget(group)

        layout.addStretch()
        return tab

    def _build_log_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        top = QHBoxLayout()
        clear_button = QPushButton("Clear Log")
        clear_button.clicked.connect(self.log_output.clear)
        copy_button = QPushButton("Copy Log")
        copy_button.clicked.connect(lambda: QApplication.clipboard().setText(self.log_output.toPlainText()))
        top.addWidget(clear_button)
        top.addWidget(copy_button)
        top.addStretch()
        layout.addLayout(top)

        layout.addWidget(self.log_output)
        return tab

    def default_commands(self) -> Dict[str, str]:
        return {
            "Gazebo": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "source /opt/ros/humble/share/aerostack2/local_setup.bash",
                "# Edit this to your actual project launch command:",
                "cd aerostack_examples/project_gazebo",
                "./run_project.sh",
            ]),
            "GroundStation": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "source /opt/ros/humble/share/aerostack2/local_setup.bash",
                "# Edit this to your actual RViz / ground station command:",
                "cd aerostack_examples/project_gazebo",
                "./run_ground_station.sh",
            ]),
            "Planner": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "# Edit this to your actual DECK-GA / QuickNav planner command:",
                "# Example placeholder only:",
                "python3 deckga_quicknav_ros2/deckga_quicknav_planner.py \\",
                "  --num_uavs {NUM_UAVS} \\",
                "  --output {MISSION_FILE}",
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
                "# Edit this to your actual pose logging script:",
                "bash scripts/start_pose_logging.sh {RUN_ID}",
            ]),
            "StopLogger": "\n".join([
                "cd {PROJECT_DIR}",
                "# Edit this to your actual stop logging script:",
                "bash scripts/stop_pose_logging.sh {RUN_ID}",
            ]),
            "Analysis": "\n".join([
                "cd {PROJECT_DIR}",
                "source /opt/ros/humble/setup.bash",
                "# Edit this to your actual analysis command:",
                "python3 analyse_run.py --run_dir {RUN_DIR}",
            ]),
        }

    def context(self) -> Dict[str, str]:
        project_dir = Path(self.project_dir.text()).expanduser()
        run_id = self.run_id.text().strip() or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = project_dir / "runs" / run_id

        return {
            "PROJECT_DIR": str(project_dir),
            "MISSION_FILE": str(Path(self.mission_file.text()).expanduser()),
            "RUN_ID": run_id,
            "RUN_DIR": str(run_dir),
            "NUM_UAVS": str(self.num_uavs.value()),
            "WIND_SPEED": str(self.wind_speed.value()),
            "PAYLOAD_MASS": str(self.payload_mass.value()),
            "WAYPOINT_NOISE": str(self.waypoint_noise.value()),
            "FIRST_WP_WAIT": str(self.first_wp_wait.value()),
        }

    def render_command(self, name: str) -> str:
        command = self.command_inputs[name].toPlainText()
        ctx = self.context()
        try:
            return command.format(**ctx)
        except KeyError as exc:
            missing = str(exc).strip("'")
            raise ValueError(f"Unknown placeholder {{{missing}}} in {name} command.") from exc

    def start_command(self, name: str) -> None:
        try:
            command = self.render_command(name)
        except ValueError as exc:
            QMessageBox.warning(self, "Command placeholder error", str(exc))
            return

        project_dir = str(Path(self.project_dir.text()).expanduser())
        self.process_manager.start(name, command, cwd=project_dir)

    def append_log(self, source: str, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] [{source}] {message}"
        QTimer.singleShot(0, lambda: self.log_output.appendPlainText(line))

    def update_status(self) -> None:
        parts = []
        for name in self.command_inputs.keys():
            if self.process_manager.is_running(name):
                parts.append(f"{name}: running")
        self.status_label.setText(" | ".join(parts) if parts else "Ready")

    def browse_project_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select Project Directory", self.project_dir.text())
        if selected:
            self.project_dir.setText(selected)

    def browse_mission_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Mission File",
            self.project_dir.text(),
            "Mission files (*.pkl);;All files (*)",
        )
        if selected:
            self.mission_file.setText(selected)

    def new_run_id(self) -> None:
        self.run_id.setText(datetime.now().strftime("run_%Y%m%d_%H%M%S"))

    def save_config(self) -> None:
        data = {
            "project_dir": self.project_dir.text(),
            "mission_file": self.mission_file.text(),
            "run_id": self.run_id.text(),
            "num_uavs": self.num_uavs.value(),
            "wind_speed": self.wind_speed.value(),
            "payload_mass": self.payload_mass.value(),
            "waypoint_noise": self.waypoint_noise.value(),
            "first_wp_wait": self.first_wp_wait.value(),
            "commands": {name: editor.toPlainText() for name, editor in self.command_inputs.items()},
        }

        try:
            CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
            QMessageBox.information(self, "Saved", f"Config saved to:\n{CONFIG_FILE}")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def load_config(self, silent: bool = False) -> None:
        if not CONFIG_FILE.exists():
            if not silent:
                QMessageBox.information(self, "No config", f"No saved config found at:\n{CONFIG_FILE}")
            return

        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            self.project_dir.setText(data.get("project_dir", self.project_dir.text()))
            self.mission_file.setText(data.get("mission_file", self.mission_file.text()))
            self.run_id.setText(data.get("run_id", self.run_id.text()))
            self.num_uavs.setValue(int(data.get("num_uavs", self.num_uavs.value())))
            self.wind_speed.setValue(float(data.get("wind_speed", self.wind_speed.value())))
            self.payload_mass.setValue(float(data.get("payload_mass", self.payload_mass.value())))
            self.waypoint_noise.setValue(float(data.get("waypoint_noise", self.waypoint_noise.value())))
            self.first_wp_wait.setValue(float(data.get("first_wp_wait", self.first_wp_wait.value())))

            commands = data.get("commands", {})
            for name, text in commands.items():
                if name in self.command_inputs:
                    self.command_inputs[name].setPlainText(text)

            if not silent:
                QMessageBox.information(self, "Loaded", f"Config loaded from:\n{CONFIG_FILE}")
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    def closeEvent(self, event) -> None:
        running = [name for name in self.command_inputs if self.process_manager.is_running(name)]
        if running:
            reply = QMessageBox.question(
                self,
                "Processes still running",
                "Some processes are still running. Stop all and exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return

            self.process_manager.stop_all()

        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    window = Dashboard()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
