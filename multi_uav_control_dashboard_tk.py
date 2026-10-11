#!/usr/bin/env python3
"""Taj Foley — EGH490 Multi-UAV Ground Control Dashboard, V9.1 · MultiUAV SERF integration.

Run directly from the project directory (ROS is sourced automatically):
    python3 -X faulthandler multi_uav_control_dashboard_tk.py

The expandable UI, command templates, map and telemetry behaviour are retained.
ROS runs in a separate process; callbacks never access Tk widgets.
Mission pickle preview accepts explicit coordinate routes, not arbitrary schemas.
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
import json
import math
import time
import traceback
from collections import deque
from itertools import combinations
from tkinter import messagebox, simpledialog
import re
import shlex
import sys
import pickle
import hashlib
import xml.etree.ElementTree as ET
import tempfile
import shutil


def bootstrap_ros():
    """Source installed ROS once; never execute the experimental repo setup scripts."""
    if os.environ.get('MULTIUAV_ROS_READY') == '1':
        return
    ros = Path('/opt/ros/humble/setup.bash')
    setup = Path(os.environ.get('SERF_AS2_SETUP', '/opt/ros/humble/share/aerostack2/local_setup.bash'))
    if not ros.is_file() or not setup.is_file():
        print('ROS/Aerostack2 setup unavailable; dashboard preview only.', flush=True)
        return
    command = ('set -e\nsource "$1"\nsource "$2"\n'
               'export MULTIUAV_ROS_READY=1\nexec /usr/bin/python3 "$3" "${@:4}"')
    os.execv('/bin/bash', ['bash', '-c', command, 'dashboard', str(ros), str(setup),
                          str(Path(__file__).resolve()), *sys.argv[1:]])


def follow_recording_camera(ign, env, process, world_name, stop):
    """Set up the recording view once; never block the launch or Tk thread."""
    deadline = time.monotonic() + 180

    def request(service, request_type, reply_type, payload):
        if stop.is_set() or process.poll() is not None:
            return ''
        try:
            result = subprocess.run(
                [ign, 'service', '-s', service, '--reqtype', request_type,
                 '--reptype', reply_type, '--timeout', '2000', '--req', payload],
                env=env, capture_output=True, text=True, timeout=5)
            return result.stdout if result.returncode == 0 else ''
        except (OSError, subprocess.TimeoutExpired):
            return ''

    def accepted(reply):
        return re.search(r'\bdata:\s*true\b', reply) is not None

    while not stop.is_set() and process.poll() is None and time.monotonic() < deadline:
        scene = request(f'/world/{world_name}/scene/info',
                        'ignition.msgs.Empty', 'ignition.msgs.Scene', '')
        if re.search(r'\bname:\s*"drone0"', scene):
            follow = request('/gui/follow', 'ignition.msgs.StringMsg',
                             'ignition.msgs.Boolean', 'data: "drone0"')
            if accepted(follow):
                offset = request('/gui/follow/offset', 'ignition.msgs.Vector3d',
                                 'ignition.msgs.Boolean', 'x: 0, y: 0, z: 8')
                if accepted(offset):
                    print('[Dashboard] Recording camera: following drone0, 8 m above.',
                          flush=True)
                    return
        stop.wait(2)
    if not stop.is_set() and process.poll() is None:
        print('[Dashboard] Automatic camera setup timed out; simulation remains running.',
              flush=True)


def launch_dashboard_simulation(project, terrain, config, renderer):
    """Keep AS2 spawning/bridges, enforcing the same renderer as the GUI."""
    import yaml
    if renderer not in ('ogre', 'ogre2'):
        raise ValueError('Renderer must be ogre or ogre2')
    project, terrain, config = map(lambda p: Path(p).expanduser().resolve(), (project, terrain, config))
    with config.open() as stream:
        simulation = yaml.safe_load(stream)
    world_name = simulation.get('world_name', '')
    world = terrain / 'worlds' / (world_name + '.sdf')
    if not world.is_file():
        raise FileNotFoundError(f'World not found: {world}. Select the terrain repository containing this world.')
    from ament_index_python.packages import get_package_share_directory
    assets = Path(get_package_share_directory('as2_gazebo_assets'))
    env = os.environ.copy()
    resources = [terrain / 'models', terrain / 'worlds', assets / 'models', assets / 'worlds']
    for name in ('GZ_SIM_RESOURCE_PATH', 'IGN_GAZEBO_RESOURCE_PATH'):
        env[name] = os.pathsep.join(map(str, resources))
    env['LIBGL_ALWAYS_SOFTWARE'] = '1'
    real_ign = shutil.which('ign')
    if not real_ign:
        raise RuntimeError('Ignition Gazebo executable not found in the ROS environment.')
    # The AS2 launch owns model generation, creation and bridges. A private,
    # temporary CLI adapter adds the renderer flag to its Gazebo invocation.
    # Nothing in /opt, the repo setup scripts, models or textures is modified.
    with tempfile.TemporaryDirectory(prefix='multi-uav-gazebo-') as temporary:
        folder = Path(temporary)
        gui = folder / 'gui.config'
        gui.write_text(OGRE_GUI.replace('<engine>ogre2</engine>', f'<engine>{renderer}</engine>')
                       .replace('0 -90 90 0 0.65 1.57', '0 -180 320 0 0.85 1.57'))
        adapter = folder / 'ign'
        # ros_gz_sim invokes `ruby <resolved ign> ...`, so this must be Ruby,
        # even when called explicitly through the interpreter instead of PATH.
        adapter.write_text('#!/usr/bin/env ruby\n'
                           'if ARGV.first == "gazebo"\n'
                           '  renderer = ENV.fetch("MULTIUAV_GAZEBO_RENDERER")\n'
                           '  warn "[Dashboard] Gazebo renderer: #{renderer}"\n'
                           '  ARGV.concat(["--render-engine", renderer])\n'
                           'end\n'
                           'exec(ENV.fetch("MULTIUAV_REAL_IGN"), *ARGV)\n')
        adapter.chmod(0o700)
        env['MULTIUAV_REAL_IGN'] = real_ign
        env['MULTIUAV_GAZEBO_RENDERER'] = renderer
        env['PATH'] = str(folder) + os.pathsep + env.get('PATH', '')
        print(f'[Dashboard] World: {world}\n[Dashboard] Resources: {env["GZ_SIM_RESOURCE_PATH"]}', flush=True)
        process = subprocess.Popen(['ros2', 'launch', 'as2_gazebo_assets', 'launch_simulation.py',
                                    f'simulation_config_file:={config}', f'gui_config_file:={gui}'],
                                   cwd=project, env=env)
        camera_stop = threading.Event()
        camera_thread = threading.Thread(
            target=follow_recording_camera,
            args=(real_ign, env, process, world_name, camera_stop),
            name='gazebo-recording-camera', daemon=True)
        camera_thread.start()
        try:
            return process.wait()
        except KeyboardInterrupt:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()
            return 130
        finally:
            camera_stop.set()
            camera_thread.join(timeout=6)

OGRE_GUI = '''<gui>
  <plugin filename="MinimalScene" name="3D View">
    <engine>ogre2</engine><scene>scene</scene>
    <ambient_light>0.4 0.4 0.4</ambient_light>
    <background_color>0.8 0.8 0.8</background_color>
    <camera_pose>0 -90 90 0 0.65 1.57</camera_pose>
  </plugin>
  <plugin filename="GzSceneManager" name="Scene Manager"/>
  <plugin filename="CameraTracking" name="Camera tracking"/>
  <plugin filename="WorldControl" name="World control"/>
  <plugin filename="WorldStats" name="World stats"/>
  <plugin filename="EntityTree" name="Entity tree"/>
</gui>'''

DEFAULT_COMMANDS = {}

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

class RosTelemetryWorker:
    """ROS subscriptions owned entirely by the telemetry subprocess."""
    def __init__(self, namespaces, templates, log, emit):
        self.namespaces = namespaces
        self.templates = templates
        self.log = log
        self.emit = emit
        self.stop_event = threading.Event()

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
    def send(packet):
        try:
            channel.send(json.dumps(packet).encode('utf-8'))
        except (BlockingIOError, OSError):
            # Drop packets under load instead of blocking ROS or Tk.
            pass
    log = lambda source, text: send({'kind': 'log', 'text': text})
    emit = lambda ns, field, value: send({
        'kind': 'sample', 'namespace': ns, 'field': field,
        'time': time.monotonic(), 'value': value})
    worker = RosTelemetryWorker(json.loads(sys.argv[3]), json.loads(sys.argv[4]), log, emit)
    signal.signal(signal.SIGTERM, lambda *_: worker.stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: worker.stop_event.set())
    try:
        worker.run()
    finally:
        channel.close()

def parse_route_data(data, namespaces, frame=''):
    """Accept explicit coordinate routes only. Never guess permutation semantics."""
    if not isinstance(data, dict):
        raise ValueError('Expected a dictionary containing routes or paths.')
    if 'quicknav_paths' in data:
        from scripts.serf_dashboard_tools import preview_routes
        data = {'routes': preview_routes(data), 'frame_id': 'earth'}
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

class GroundControlDashboard(tk.Tk):
    """Application state, UI and mission workflow; no legacy dashboard superclass."""

    COLORS = ['#087e8b', '#b75e00', '#7545b8', '#267549', '#b22a56']

    STEPS = [('Gazebo', '1  Gazebo'), ('Aerostack2', '2  Aerostack2'),
             ('GroundStation', '3  RViz / ground station'), ('Planner', '4  Plan routes'),
             ('Markers', '5  RViz routes'), ('DryRun', '6  Check mission'), ('Mission', '7  Run + record'),
             ('Analysis', '8  Analyse run')]

    def __init__(self):
        super().__init__()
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
        project = Path(os.environ.get('UAV_PROJECT_DIR', str(Path(__file__).resolve().parent))).expanduser()
        generated = project / 'serf/dipraj'
        self.world_file_var = tk.StringVar(value=str(generated / 'aerostack_examples/02_examples_gazebo_project/project_gazebo/config/world_swarm.yaml'))
        self.terrain_dir_var = tk.StringVar(value=str(project))
        self.ros_setup_var = tk.StringVar(value=os.environ.get('SERF_AS2_SETUP', '/opt/ros/humble/share/aerostack2/local_setup.bash'))
        self.renderer_var = tk.StringVar(value=os.environ.get('SERF_RENDERER', 'ogre'))
        self.project_dir_var = tk.StringVar(value=str(project))
        self.mission_file_var = tk.StringVar(value=str(project / 'serf/dipraj/deckga_quicknav_ros2/data/deckga_quicknav_output_serf_demo.pkl'))
        self.run_id_var = tk.StringVar(value='No run created')
        self.run_label_var = tk.StringVar(value='baseline')
        self.first_wp_wait_var = tk.DoubleVar(value=4.0)
        self.separation_warning_var = tk.DoubleVar(value=5.0)
        self.separation_critical_var = tk.DoubleVar(value=3.0)
        self.log_queue = queue.Queue()
        self._closing = False
        self.camera_target = tk.StringVar(value='drone0')
        self.camera_height = tk.DoubleVar(value=8.0)
        self.camera_height_label = tk.StringVar(value='8.0 m')
        self.camera_status = tk.StringVar(value='Default on launch: follow drone0 at 8 m.')
        self.camera_results = queue.Queue()
        self.camera_busy = False
        self.process_manager = ProcessManager(self.enqueue_log)
        self.command_widgets = {}
        self._build_ui()
        self.after(50, self.process_log_queue)
        self.protocol('WM_DELETE_WINDOW', self.on_close)
        self.title('Multi-UAV Ground Control • V9.1 · SERF integration')
        self.geometry(f'{min(1440, self.winfo_screenwidth()-60)}x{min(920, self.winfo_screenheight()-100)}')
        self.minsize(980, 650)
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
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill='both', expand=True)
        self.gcs = self.build_gcs(self.notebook)
        self.notebook.add(self.gcs, text='Mission / GCS')
        self.setup_tab = self._build_control_tab(self.notebook)
        self.notebook.add(self.setup_tab, text='Setup')
        self.notebook.add(self._build_camera_tab(self.notebook), text='Gazebo camera')
        self.notebook.add(self._build_commands_tab(self.notebook), text='Commands')
        self.logs_tab = self._build_logs_tab(self.notebook)
        self.notebook.add(self.logs_tab, text='Logs')
        self.log_text.configure(bg='#f7f7f7', fg='#111111')

    def _build_camera_tab(self, parent):
        frame = ttk.Frame(parent, padding=24)
        ttk.Label(frame, text='Gazebo recording camera',
                  font=('TkDefaultFont', 16, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='Launch Gazebo first. These controls move the camera, not the UAVs.').pack(anchor='w', pady=(6, 18))
        controls = ttk.LabelFrame(frame, text='Follow a UAV', padding=16)
        controls.pack(fill='x')
        ttk.Label(controls, text='Target UAV').grid(row=0, column=0, sticky='w', pady=8)
        target = ttk.Combobox(controls, textvariable=self.camera_target,
                              values=self.namespaces, state='readonly', width=20)
        target.configure(postcommand=lambda: target.configure(values=self.namespaces))
        target.grid(row=0, column=1, sticky='w')
        ttk.Label(controls, text='Height above UAV').grid(row=1, column=0, sticky='w', padx=(0, 20))
        slider = ttk.Scale(controls, from_=2, to=60, variable=self.camera_height,
                           command=lambda value: self.camera_height_label.set(f'{float(value):.1f} m'))
        slider.grid(row=1, column=1, sticky='ew', pady=16)
        ttk.Label(controls, textvariable=self.camera_height_label, width=9).grid(row=1, column=2, padx=12)
        controls.columnconfigure(1, weight=1)
        presets = ttk.Frame(controls)
        presets.grid(row=2, column=1, sticky='w')
        for height in (8, 12, 20, 30):
            ttk.Button(presets, text=f'{height} m',
                       command=lambda h=height: self._camera_preset(h)).pack(side='left', padx=(0, 6))
        actions = ttk.Frame(frame)
        actions.pack(fill='x', pady=20)
        self.camera_buttons = []
        for label, action in [('Follow / apply height', 'follow'),
                              ('Stop following', 'stop'), ('Map overview', 'overview')]:
            button = ttk.Button(actions, text=label, command=lambda a=action: self._camera_action(a))
            button.pack(side='left', padx=(0, 10))
            self.camera_buttons.append(button)
        ttk.Label(frame, text='Adjust the slider, then click Follow / apply height.\n'
                  'Stop following leaves the camera where it is. Map overview restores the wide terrain view.\n'
                  'Each new Gazebo launch starts with drone0 at 8 m.').pack(anchor='w')
        ttk.Label(frame, textvariable=self.camera_status, wraplength=850).pack(anchor='w', pady=20)
        self.after(100, self._camera_poll)
        return frame

    def _camera_preset(self, height):
        self.camera_height.set(height)
        self.camera_height_label.set(f'{height:.1f} m')

    def _camera_action(self, action):
        if self.camera_busy or self._closing:
            return
        ign = shutil.which('ign')
        if not ign:
            self.camera_status.set('Ignition executable not found. Start the dashboard with ROS available.')
            return
        target = self.camera_target.get()
        height = round(self.camera_height.get(), 1)
        if action == 'follow' and target not in self.namespaces:
            self.camera_status.set('Select a UAV from the current fleet.')
            return
        boolean = 'ignition.msgs.Boolean'
        requests = []
        if action == 'follow':
            requests = [('/gui/follow', 'ignition.msgs.StringMsg', 'data: ' + json.dumps(target)),
                        ('/gui/follow/offset', 'ignition.msgs.Vector3d', f'x: 0, y: 0, z: {height}')]
            status = f'Follow request accepted: {target}, {height:.1f} m above. Allow the view to settle.'
        else:
            requests = [('/gui/follow', 'ignition.msgs.StringMsg', 'data: ""')]
            status = 'Following stopped. Camera position held.'
            if action == 'overview':
                requests.append(('/gui/move_to/pose', 'ignition.msgs.GUICamera',
                                 'pose: {position: {x: 0, y: -180, z: 180}, '
                                 'orientation: {x: -0.270598, y: 0.270598, z: 0.653281, w: 0.653281}}'))
                status = 'Map overview requested. Following stopped.'
        self.camera_busy = True
        self.camera_status.set('Applying camera settings…')
        for button in self.camera_buttons:
            button.configure(state='disabled')

        def work():
            try:
                for service, request_type, payload in requests:
                    result = subprocess.run(
                        [ign, 'service', '-s', service, '--reqtype', request_type,
                         '--reptype', boolean, '--timeout', '3000', '--req', payload],
                        capture_output=True, text=True, timeout=6)
                    if result.returncode or not re.search(r'\bdata:\s*true\b', result.stdout):
                        raise RuntimeError(f'{service} did not acknowledge the request. Check Gazebo is open and the camera plugin is ready.')
                self.camera_results.put(status)
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                self.camera_results.put(f'Camera command failed: {exc}')
        threading.Thread(target=work, name='gazebo-camera-control', daemon=True).start()

    def _camera_poll(self):
        if self._closing:
            return
        try:
            message = self.camera_results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.camera_busy = False
            self.camera_status.set(message)
            self.enqueue_log('Camera', message)
            for button in self.camera_buttons:
                button.configure(state='normal')
        self.after(100, self._camera_poll)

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
        ttk.Label(project, text='Fleet names drive telemetry and separation. Simulator vehicles come from world_swarm.yaml; mission CSVs are written by the SERF executor on exit.', wraplength=850).grid(row=3, column=0, columnspan=3, sticky='w', pady=5)
        row = ttk.Frame(project); row.grid(row=4, column=0, columnspan=3, sticky='w')
        ttk.Button(row, text='ROS topic settings', command=self.edit_topics).pack(side='left')
        ttk.Button(row, text='Export requirements.txt', command=self.export_requirements).pack(side='left', padx=8)
        self._entry_row(project, 'Simulation YAML', self.world_file_var, self.browse_world, 5)
        self._entry_row(project, 'QCR terrain repository', self.terrain_dir_var, self.browse_terrain, 6)
        self._entry_row(project, 'Aerostack2 setup.bash', self.ros_setup_var, self.browse_ros_setup, 8)
        ttk.Label(project, text='Gazebo renderer').grid(row=9, column=0, sticky='w')
        ttk.Combobox(project, textvariable=self.renderer_var, values=['ogre', 'ogre2'], state='readonly').grid(row=9, column=1, sticky='w')
        ttk.Label(project, text='Restart through run_serf_dashboard.sh after changing the ROS workspace; telemetry inherits the launch environment.').grid(row=10, column=0, columnspan=3, sticky='w')
        ttk.Button(project, text='Load SERF setup and aerial map', command=self.load_serf_setup).grid(row=7, column=1, sticky='w', pady=6)
        run = ttk.LabelFrame(frame, text='Mission and logging', padding=10); run.pack(fill='x', pady=8)
        ttk.Label(run, text='Run label').grid(row=0, column=0, sticky='w')
        ttk.Entry(run, textvariable=self.run_label_var, width=30).grid(row=0, column=1, sticky='w', padx=5)
        ttk.Label(run, text='Actual run folder').grid(row=1, column=0, sticky='w', pady=8)
        ttk.Entry(run, textvariable=self.run_id_var, state='readonly', width=65).grid(row=1, column=1, columnspan=3, sticky='ew', padx=5)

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
        ttk.Label(maps, text='QuickNav preview uses executor defaults: auto offset, XY clamp ±60 m, Z clamp 0–300 m. Edited execution transforms require a matching preview. Demo points are not surveyed KML targets.', wraplength=850).grid(row=3, column=0, columnspan=3, sticky='w', pady=8)
        ttk.Button(frame, text='Session cleanup guidance', command=lambda: self.start_command('Clean')).pack(anchor='w', pady=8)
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
        self.log_queue.put((source, message))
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
        if (self.telemetry and self.telemetry.is_alive()) or self.process_manager.is_running('Mission') :
            messagebox.showinfo('Fleet','Disconnect telemetry and stop the mission/logging before changing the fleet.');return False
        self.namespaces=names;self.selector.configure(values=names)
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
        """Resolve command values once; quote user-controlled paths for Bash."""
        project = Path(self.project_dir_var.get()).expanduser()
        gazebo = project / 'serf/dipraj/aerostack_examples/02_examples_gazebo_project/project_gazebo'
        paths = {
            'AS2_SETUP': str(Path(self.ros_setup_var.get()).expanduser()),
            'DASHBOARD_FILE': str(Path(__file__).resolve()),
            'RENDERER': self.renderer_var.get(),
            'NAMESPACE_CSV': ','.join(self.namespaces),
            'PROJECT_DIR': str(project),
            'SERF_DIR': str(project / 'serf/dipraj'),
            'TOOLS_FILE': str(project / 'scripts/serf_dashboard_tools.py'),
            'PROJECT_GAZEBO_DIR': str(gazebo),
            'WORLD_SWARM_FILE': str(Path(self.world_file_var.get()).expanduser()),
            'TERRAIN_DIR': str(Path(self.terrain_dir_var.get()).expanduser()),
            'MISSION_FILE': str(Path(self.mission_file_var.get()).expanduser()),
            'RUN_ID': self.run_id_var.get().strip(),
            'RUN_LABEL': self.run_label_var.get().strip() or 'baseline',
        }
        context = {key: shlex.quote(value) for key, value in paths.items()}
        context.update({
            'FIRST_WP_WAIT': str(self.first_wp_wait_var.get()),
            'NUM_UAVS': str(len(self.namespaces)),
            'NAMESPACES': ' '.join(shlex.quote(ns) for ns in self.namespaces),
            'SEPARATION_WARNING': str(self.separation_warning_var.get()),
            'SEPARATION_CRITICAL': str(self.separation_critical_var.get()),
        })
        return context

    def default_commands(self):
        base = ('set -e\nsource /opt/ros/humble/setup.bash\nsource {AS2_SETUP}\n'
                'export GZ_SIM_RESOURCE_PATH={TERRAIN_DIR}/models:{TERRAIN_DIR}/worlds:/opt/ros/humble/share/as2_gazebo_assets/models:/opt/ros/humble/share/as2_gazebo_assets/worlds\n'
                'export IGN_GAZEBO_RESOURCE_PATH="$GZ_SIM_RESOURCE_PATH"\n'
                'cd {SERF_DIR}\n')
        executor = 'python3 deckga_quicknav_ros2/deckga_serf_execute.py --deckga_pkl {MISSION_FILE} --namespaces {NAMESPACE_CSV} --clamp_xy '
        gazebo = ('set -e\nsource /opt/ros/humble/setup.bash\nsource {AS2_SETUP}\n'
                  'exec /usr/bin/python3 {DASHBOARD_FILE} --dashboard-simulation '
                  '{PROJECT_DIR} {TERRAIN_DIR} {WORLD_SWARM_FILE} {RENDERER}')
        return {
            'Planner': base + 'python3 {TOOLS_FILE} prepare --root {SERF_DIR}\n'
                'python3 DECK_GA.py --points_pkl data/points/points_serf_demo.pkl --num_uavs 3 --start_points="-15.2,-8.58,123.22;-11.2,-8.58,123.0;-13.2,-6.08,122.96" --out_pkl deckga_ros2/data/deckga_output_serf_demo.pkl --no_plot\n'
                'python3 DECKGA_QuickNav.py --deckga_pkl deckga_ros2/data/deckga_output_serf_demo.pkl --obstacles_pkl data/obstacles/obstacles_serf_demo.pkl --out_pkl {MISSION_FILE}',
            'Gazebo': gazebo,
            'Aerostack2': base + "cd {PROJECT_GAZEBO_DIR}\nscript -q -e -f -c 'bash ./launch_as2.bash -m -s' /dev/null",
            'GroundStation': base + "cd {PROJECT_GAZEBO_DIR}\nscript -q -e -f -c 'bash ./launch_ground_station.bash -m -t -v' /dev/null",
            'Markers': base + 'python3 deckga_quicknav_ros2/rviz_serf_marker_node.py --quicknav_pkl {MISSION_FILE} --clamp_xy --line_width 0.15 --wp_scale 0.5',
            'DryRun': base + executor + '--dry_run',
            'Mission': base + executor + '--speed 1.0 --takeoff_settle_s 6 --first_wp_wait --ensure_reach --wp_settle_s 0.9 --log_dir results_csv_serf_demo --run_tag {RUN_LABEL}',
            'Analysis': 'cd {PROJECT_DIR}\npython3 {TOOLS_FILE} logs --root {SERF_DIR}',
            'Clean': "printf '%s\\n' 'Use Stop processes for managed jobs. Check detached tmux sessions with tmux ls; close only sessions belonging to this simulation.'",
        }

    def browse_ros_setup(self):
        path = filedialog.askopenfilename(title='Select Aerostack2 setup.bash')
        if path: self.ros_setup_var.set(path)

    def browse_world(self):
        path = filedialog.askopenfilename(filetypes=[('Simulation configuration', '*.yaml *.yml *.json')])
        if path: self.world_file_var.set(path)

    def browse_terrain(self):
        path = filedialog.askdirectory(title='Select the QCR terrain repository')
        if path: self.terrain_dir_var.set(path)

    def load_serf_setup(self):
        """Load existing prepared assets; never regenerate or alter flight heights."""
        try:
            generated = Path(self.project_dir_var.get()).expanduser() / 'serf/dipraj'
            terrain = Path(self.terrain_dir_var.get()).expanduser()
            world = Path(self.world_file_var.get()).expanduser()
            mission = Path(self.mission_file_var.get()).expanduser()
            import yaml
            with world.open() as stream:
                world_name = yaml.safe_load(stream)['world_name']
            world_sdf = terrain / 'worlds' / (world_name + '.sdf')
            model = None
            for include in ET.parse(world_sdf).findall('.//include'):
                uri = include.findtext('uri', '')
                if uri.startswith('model://'):
                    candidate = terrain / 'models' / uri[len('model://'):]
                    if (candidate / 'model.sdf').is_file() and ET.parse(candidate / 'model.sdf').find('.//visual/geometry/heightmap') is not None:
                        model = candidate
                        break
            if model is None:
                raise ValueError(f'No terrain heightmap model found in {world_sdf}')
            heightmap = ET.parse(model / 'model.sdf').find('.//visual/geometry/heightmap')
            diffuse = heightmap.findtext('texture/diffuse', '')
            image_path = (terrain / 'models' / diffuse[len('model://'):]
                          if diffuse.startswith('model://') else model / diffuse)
            for path in (world, model / 'model.sdf', image_path):
                if not path.is_file(): raise ValueError(f'Missing asset: {path}\nRun Plan routes first or check the repository paths.')
            heightmap = ET.parse(model / 'model.sdf').find('.//visual/geometry/heightmap')
            if heightmap is None: raise ValueError('Terrain visual heightmap not found.')
            sx, sy, _ = map(float, heightmap.findtext('size').split())
            px, py, _ = map(float, heightmap.findtext('pos', '0 0 0').split())
            if not all(math.isfinite(v) for v in (sx,sy,px,py)) or min(sx,sy)<=0:
                raise ValueError('Invalid terrain dimensions.')
            from PIL import Image
            with Image.open(image_path) as source: image = source.convert('RGB')
            routes, frame = {}, 'earth'
            if mission.is_file():
                with mission.open('rb') as source:
                    routes, frame = parse_route_data(RouteUnpickler(source).load(), self.namespaces, 'earth')
            self.world_file_var.set(str(world)); self.mission_file_var.set(str(mission))
            self.routes, self.route_frame = routes, frame
            self.route_source, self.route_digest = mission.resolve(), self.file_digest(mission) if mission.is_file() else None
            self.route_frame_var.set(frame); self._display_frame = self.map_frame = frame
            self.image_bounds = self.map_bounds = (px-sx/2,px+sx/2,py-sy/2,py+sy/2)
            self.map_image = image; self.map_photo = None
            self.add_event('SERF routes and raw aerial image loaded. Verify orientation and flight altitude reference before execution.')
        except Exception as exc: messagebox.showerror('SERF setup', str(exc))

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
        if name=='Clean' and self.process_manager.is_running('Mission'):
            messagebox.showinfo('Clean','Stop the mission process and logging first.');return
        if name=='StartLogging' and self.logging_state not in ('Not started','Stopped'):
            messagebox.showinfo('Logging','Logging has already been started. Stop logging before starting another run.');return
        if name in ('Planner', 'Mission', 'DryRun', 'Aerostack2') and self.namespaces != ['drone0', 'drone1', 'drone2']:
            messagebox.showerror('SERF fleet', 'This demo configuration requires drone0,drone1,drone2. Update the simulator and planner together before changing the fleet.');return
        if name=='Mission':
            if not all(self.sample(ns,'pose') for ns in self.namespaces):
                messagebox.showinfo('Mission not ready','Connect ROS and wait for fresh poses from every configured UAV.');return
            mission=Path(self.mission_file_var.get()).expanduser()
            if not mission.is_file():messagebox.showerror('Mission','Selected mission file does not exist.');return
            try:
                with mission.open('rb') as f: data = RouteUnpickler(f).load()
                if 'quicknav_paths' not in data: raise ValueError('SERF executor requires quicknav_paths; select the QuickNav output.')
                parse_route_data(data, self.namespaces, 'earth')
            except Exception as exc:
                messagebox.showerror('Mission format', str(exc));return
            self.load_mission_routes(quiet=True)
        try:
            warning,critical=float(self.separation_warning_var.get()),float(self.separation_critical_var.get())
            if not math.isfinite(warning) or not math.isfinite(critical) or not 0<=critical<=warning:raise ValueError('Use 0 ≤ critical ≤ warning separation.')
            wait=float(self.first_wp_wait_var.get())
            if not math.isfinite(wait) or wait<0:raise ValueError('First waypoint wait must be finite and non-negative.')
            command=self.render_command(name)
            if not Path(self.project_dir_var.get()).expanduser().is_dir():raise ValueError('Project directory does not exist.')
            if name=='Gazebo' and not Path(self.world_file_var.get()).expanduser().is_file():
                raise ValueError('Select an existing Simulation YAML in Setup.')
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
        root = Path(self.project_dir_var.get()).expanduser() / 'serf/dipraj/results_csv_serf_demo'
        files = sorted(root.glob('*_summary.csv'), key=lambda p: p.stat().st_mtime) if root.exists() else []
        if self.process_manager.is_running('Mission'):
            self.logging_state = 'CSV buffered until exit'
        elif files:
            self.logging_state = 'CSV available · inspect results'
            self.run_id_var.set(str(files[-1]))
        else:
            self.logging_state = 'Not started'

    def stop_all_async(self):
        if self._closing_worker and self._closing_worker.is_alive():return
        self.stopping.update(n for n in self.process_manager.processes if self.process_manager.is_running(n))
        self._closing_worker=threading.Thread(target=self.process_manager.stop_all,daemon=True);self._closing_worker.start()
        self.add_event('Stopping managed processes. Detached tmux launch sessions may remain; inspect them with tmux ls.')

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
        """Run one UI update on the Tk thread; ROS stays in its own process."""
        if self._closing:
            return
        self.handle_events()
        self._receive_telemetry()
        now = time.monotonic()
        self._refresh_processes(now)
        fresh = self._refresh_fleet()
        closest, known, pair_ids = self._refresh_separation()
        self._refresh_workflow(fresh)
        self._refresh_summary(now, fresh, closest, known, pair_ids)
        self.draw_map(self.namespaces)
        self.draw_attitude()
        self.after(150, self.refresh_gcs)

    def _receive_telemetry(self):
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

    def _refresh_processes(self, now):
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

    def _refresh_fleet(self):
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
        return fresh

    def _refresh_separation(self):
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
        return closest, known, pair_ids

    def _refresh_workflow(self, fresh):
        for name,button in self.step_buttons.items():
            running=self.process_manager.is_running(name);state=self.process_state(name)
            if name=='StartLogging' and self.logging_state!='Not started':state=self.logging_state
            self.step_labels[name].configure(text=state)
            blocked=running or (name=='Mission' and fresh!=len(self.namespaces)) or (name=='StartLogging' and self.logging_state not in ('Not started','Stopped'))
            button.configure(state='disabled' if blocked else 'normal',style='TButton')
        for name in ('Planner','Gazebo','Aerostack2','DryRun','Mission'):
            if self.process_state(name)=='Not started' and str(self.step_buttons[name]['state'])!='disabled':
                self.step_buttons[name].configure(style='Next.TButton');break

    def _refresh_summary(self, now, fresh, closest, known, pair_ids):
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

    def _build_commands_tab(self, parent):
        """
            Build the Commands tab with a scrollable list
            of editable command text boxes.
            """
        outer = ttk.Frame(parent, padding=10)
        ttk.Label(outer, text='Commands are preloaded from the updated project setup. You do not need to edit these unless paths change.', justify='left').pack(fill='x', pady=(0, 8))
        canvas = tk.Canvas(outer)
        scrollbar = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)
        scroll_frame.bind('<Configure>', lambda event: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=scroll_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        for name, command in self.default_commands().items():
            group = ttk.LabelFrame(scroll_frame, text=name, padding=6)
            group.pack(fill='x', expand=True, pady=6)
            text = tk.Text(group, height=10, wrap='none', font=('Monospace', 10))
            text.insert('1.0', command)
            text.pack(fill='x', expand=True)
            self.command_widgets[name] = text
        return outer

    def _build_logs_tab(self, parent):
        """
            Build the Logs tab with a scrollable text area
            for displaying logs.
            """
        frame = ttk.Frame(parent, padding=10)
        top = ttk.Frame(frame)
        top.pack(fill='x')
        ttk.Button(top, text='Clear Log', command=self.clear_log).pack(side='left', padx=4)
        ttk.Button(top, text='Copy Log', command=self.copy_log).pack(side='left', padx=4)
        self.log_text = tk.Text(frame, wrap='none', font=('Monospace', 10), state='disabled')
        self.log_text.pack(fill='both', expand=True, pady=8)
        return frame

    def _entry_row(self, parent, label, var, browse_cmd, row):
        """
            Create a labeled entry row with a browse button.
            """
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', pady=4)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky='ew', padx=4)
        ttk.Button(parent, text='Browse', command=browse_cmd).grid(row=row, column=2, padx=4)

    def _spin_row(self, parent, label, var, low, high, row, col, increment=1):
        """
            Create a labeled spinbox row for numeric input.
            """
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky='w', pady=4, padx=4)
        ttk.Spinbox(parent, textvariable=var, from_=low, to=high, increment=increment, width=12).grid(row=row, column=col + 1, sticky='w', pady=4, padx=4)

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
                source, message = self.log_queue.get_nowait()
                timestamp = datetime.now().strftime('%H:%M:%S')
                lines.append(f'[{timestamp}] [{source}] {message}\n')
        except queue.Empty:
            pass
        if lines and self.log_text.winfo_exists():
            self.log_text.configure(state='normal')
            self.log_text.insert('end', ''.join(lines))
            max_lines = 5000
            current_lines = int(self.log_text.index('end-1c').split('.')[0])
            if current_lines > max_lines:
                self.log_text.delete('1.0', f'{current_lines - max_lines}.0')
            self.log_text.see('end')
            self.log_text.configure(state='disabled')
        self.after(50, self.process_log_queue)

    def browse_project_dir(self):
        """
            Open a directory selection dialog to choose
            the project directory.
            """
        selected = filedialog.askdirectory(initialdir=self.project_dir_var.get())
        if selected:
            self.project_dir_var.set(selected)

    def browse_mission_file(self):
        """
            Open a file selection dialog to choose the
            mission .pkl file.
            """
        selected = filedialog.askopenfilename(initialdir=self.project_dir_var.get(), filetypes=[('Mission files', '*.pkl'), ('All files', '*.*')])
        if selected:
            self.mission_file_var.set(selected)

    def clear_log(self):
        self.log_text.configure(state='normal')
        self.log_text.delete('1.0', 'end')
        self.log_text.configure(state='disabled')

    def copy_log(self):
        """
            Copy the contents of the log text widget
            to the clipboard.
            """
        self.clipboard_clear()
        self.clipboard_append(self.log_text.get('1.0', 'end'))

if __name__ == '__main__':
    import sys
    import faulthandler
    faulthandler.enable(all_threads=True)
    if len(sys.argv) > 1 and sys.argv[1] == '--dashboard-simulation':
        sys.exit(launch_dashboard_simulation(*sys.argv[2:]))
    elif len(sys.argv) > 1 and sys.argv[1] == '--ros-telemetry-worker':
        run_ros_worker()
    else:
        bootstrap_ros()
        app = GroundControlDashboard()
        app.mainloop()


