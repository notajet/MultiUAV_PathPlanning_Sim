#!/usr/bin/env python3
"""SERF DECK-GA/QuickNav executor (local Gazebo frame, checked AS2 behaviour calls).

Retains dashboard CLI flags. Planned real-world Z values are converted to local
Gazebo Z by subtracting 114 m exactly once when input Z is in the real elevation
band. Isolates command/arrival failures per UAV so surviving UAVs continue.

Simulation-only. Check route/obstacle clearance before flight.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import os
import pickle
import subprocess
import time
import threading
import sys
import math
import shutil
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any

import numpy as np

DEFAULT_FRAME_ID = "earth"

# Legacy argument compatibility; takeoff uses measured UAV pose.
PHYSICS_RESTING_ELEVATION = 5.5


# DroneInterface compatibility
def make_drone_interface(ns: str, use_sim_time: bool, verbose: bool) -> DroneInterface:
    sig = inspect.signature(DroneInterface.__init__)
    params = sig.parameters
    kwargs = {}
    if "drone_id" in params:
        kwargs["drone_id"] = ns
    if "namespace" in params:
        kwargs["namespace"] = ns
    if "node_name" in params:
        kwargs["node_name"] = f"{ns}_interface"
    if "use_sim_time" in params:
        kwargs["use_sim_time"] = bool(use_sim_time)
    if "verbose" in params:
        kwargs["verbose"] = bool(verbose)
    try:
        return DroneInterface(**kwargs)
    except TypeError:
        return DroneInterface(ns)

def checked_result(label, result):
    # AS2 versions may return None for fire-and-forget calls; pose verification
    # handles actual execution. Explicit False or an unsuccessful result is fatal.
    if result is False or (hasattr(result, 'success') and not result.success) or (hasattr(result, 'accepted') and result.accepted is False):
        raise RuntimeError(f'{label} rejected: {result!r}')
    print(f'[AS2] {label}: return={result!r}', flush=True)
    return result

def checked_call(drone, name, *args, **kwargs):
    print(f'[AS2] {name} args={args!r} kwargs={kwargs!r}', flush=True)
    try:
        result = getattr(drone, name)(*args, **kwargs)
    except Exception as exc:
        raise RuntimeError(f'{name} raised {type(exc).__name__}: {exc}') from exc
    return checked_result(name, result)

def safe_offboard_arm(drone):
    # AS2 examples use arm -> offboard -> takeoff; do not mask service failures.
    checked_call(drone, 'arm')
    checked_call(drone, 'offboard')

def safe_takeoff(drone, height, wait):
    # AS2 takeoff height is a climb relative to the takeoff point, NOT world Z.
    try:
        return checked_call(drone, 'takeoff', float(height), 0.7, bool(wait))
    except RuntimeError as exc:
        # A TypeError is the only legitimate signature compatibility fallback.
        if 'TypeError' not in str(exc):
            raise
        return checked_call(drone, 'takeoff', height=float(height), wait=bool(wait))

def safe_land(drone, wait):
    return checked_call(drone, 'land', 0.4, bool(wait))

def safe_go_to(drone, x, y, z, speed, frame_id, wait):
    result = checked_call(drone, 'go_to', x=float(x), y=float(y), z=float(z),
                          speed=float(speed), frame_id=str(frame_id), wait=bool(wait))
    return result is not False


def request_hover_handover(drone, ns):
    """Best-effort stable position-reference handover using installed AS2 API.

    Do not invent a service/API when the installed Python interface lacks it.
    """
    candidates = (
        (getattr(drone, 'motion_ref_handler', None), 'hover'),
        (drone, 'hover'),
    )
    for owner, name in candidates:
        method = getattr(owner, name, None) if owner is not None else None
        if not callable(method):
            continue
        print(f'[HOVER HANDOVER] {ns}: invoking {type(owner).__name__}.{name}()', flush=True)
        result = method()
        if result is False:
            raise RuntimeError(f'{ns}: hover handover returned False')
        return True
    print(f'[HOVER HANDOVER] {ns}: no supported hover method on installed AS2 API; '
          'navigation will be attempted without an explicit hover reference', flush=True)
    return False


def report_goto_rejection(ns, drone, observer, stale_s, stage, exc):
    """Best-effort read-only diagnostics; never sends additional flight commands."""
    print(f'[GOTO DIAGNOSTIC] {ns}: {stage}: {type(exc).__name__}: {exc}',
          file=sys.stderr, flush=True)
    try:
        print(f'[GOTO DIAGNOSTIC] {ns}: measured pose={observer.get(ns, stale_s)}',
              flush=True)
    except Exception as pose_error:
        print(f'[GOTO DIAGNOSTIC] {ns}: pose unavailable: {pose_error}', flush=True)
    if shutil.which('ros2'):
        for label, cmd in (
            ('action info', ['ros2', 'action', 'info', f'/{ns}/GoToBehavior']),
            ('behaviour state topics', ['ros2', 'topic', 'list']),
        ):
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=5)
                output = (proc.stdout or proc.stderr).strip()
                if label == 'behaviour state topics':
                    output = '\n'.join(x for x in output.splitlines()
                                       if ns in x and any(k in x.lower() for k in
                                                      ('behav', 'control', 'platform', 'motion')))
                print(f'[GOTO DIAGNOSTIC] {ns}: {label} (rc={proc.returncode}): '
                      f'{output[:2500]}', flush=True)
            except Exception as diag_error:
                print(f'[GOTO DIAGNOSTIC] {ns}: {label} failed: {diag_error}', flush=True)
    print('[GOTO DIAGNOSTIC] Goal rejection originates server-side; run the GoTo '
          'behaviour node with debug output to determine its acceptance condition.', flush=True)


# PKL loading + transforms
def load_quicknav_pkl(pkl_path: str) -> Tuple[List[np.ndarray], np.ndarray]:
    """Loads 'quicknav_paths' (post-avoidance) - see module docstring point 1."""
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"DECK-GA+QuickNav output PKL not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if "quicknav_paths" not in data:
        raise KeyError(f"'quicknav_paths' missing. PKL keys: {list(data.keys())}")
    paths = [np.array(p, dtype=float) for p in data["quicknav_paths"]]
    for p in paths:
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"Bad path shape {p.shape}; expected (N,3)")
    offset = np.array(data.get("offset_used", [0.0, 0.0, 0.0]), dtype=float).reshape(3,)
    return paths, offset

def decide_coord_mode(paths: List[np.ndarray], offset_used: np.ndarray, coord_mode: str) -> str:
    coord_mode = coord_mode.lower().strip()
    if coord_mode in ("original", "shifted"):
        return coord_mode
    if coord_mode != "auto":
        raise ValueError("coord_mode must be one of: auto, original, shifted")
    if np.linalg.norm(offset_used[:2]) > 1e-9:
        all_min_xy = min(float(np.min(p[:, :2])) for p in paths) if paths else 0.0
        if all_min_xy >= -1e-6:
            return "shifted"
    return "original"

def map_range(v: np.ndarray, in_min: float, in_max: float, out_min: float, out_max: float) -> np.ndarray:
    v = np.clip(v, in_min, in_max)
    if abs(in_max - in_min) < 1e-9:
        return np.full_like(v, out_min)
    t = (v - in_min) / (in_max - in_min)
    return out_min + t * (out_max - out_min)

def transform_paths(
    paths: List[np.ndarray], offset_used: np.ndarray, coord_mode: str,
    xy_scale: float, xy_center_x: float, xy_center_y: float,
    clamp_xy: bool, x_min: float, x_max: float, y_min: float, y_max: float,
    zin_min: float, zin_max: float, zout_min: float, zout_max: float, z_base: float,
) -> List[np.ndarray]:
    mode = decide_coord_mode(paths, offset_used, coord_mode)
    out: List[np.ndarray] = []
    for p in paths:
        q = p.copy()
        if mode == "shifted":
            q[:, 0] -= offset_used[0]
            q[:, 1] -= offset_used[1]
            q[:, 2] -= offset_used[2]
        q[:, 0] = q[:, 0] * float(xy_scale) + float(xy_center_x)
        q[:, 1] = q[:, 1] * float(xy_scale) + float(xy_center_y)
        if bool(clamp_xy):
            q[:, 0] = np.clip(q[:, 0], float(x_min), float(x_max))
            q[:, 1] = np.clip(q[:, 1], float(y_min), float(y_max))
        # Pass-through by default (zin==zout range, z_base=0) - see module
        # docstring point 2. Kept as a real remap mechanism (not deleted) in
        # case a future SERF mission genuinely needs rescaling.
        rel_z = map_range(q[:, 2], float(zin_min), float(zin_max), float(zout_min), float(zout_max))
        q[:, 2] = rel_z + float(z_base)
        out.append(q)
    return out

def print_ranges(paths_m: List[np.ndarray]) -> Tuple[float, float, float, float, float, float]:
    if not paths_m:
        return (0, 0, 0, 0, 0, 0)
    xs = np.concatenate([p[:, 0] for p in paths_m if len(p) > 0])
    ys = np.concatenate([p[:, 1] for p in paths_m if len(p) > 0])
    zs = np.concatenate([p[:, 2] for p in paths_m if len(p) > 0])
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    zmin, zmax = float(zs.min()), float(zs.max())
    print(f"Final waypoint ranges (meters): x[{xmin:.2f},{xmax:.2f}] y[{ymin:.2f},{ymax:.2f}] z[{zmin:.2f},{zmax:.2f}]")
    return xmin, xmax, ymin, ymax, zmin, zmax


# Timing helpers (unchanged from Antarctica)
def path_length_m(path: np.ndarray) -> float:
    if path.size == 0 or len(path) < 2:
        return 0.0
    segs = path[1:, :] - path[:-1, :]
    return float(np.sum(np.linalg.norm(segs, axis=1)))

def planned_times(paths: List[np.ndarray], speed: float) -> Tuple[List[float], List[float], float]:
    v = max(float(speed), 1e-6)
    lengths = [path_length_m(p) for p in paths]
    times_s = [L / v for L in lengths]
    makespan = max(times_s) if times_s else 0.0
    return lengths, times_s, makespan

def _fmt_s(seconds: float) -> str:
    s = float(seconds)
    if s < 0:
        s = 0.0
    if s < 120.0:
        return f"{s:.2f} s"
    return f"{s/60.0:.2f} min"


# CSV logging helpers (unchanged from Antarctica)
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def write_csv(path: str, header: List[str], rows: List[List[Any]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# Action availability wait (unchanged from Antarctica)
def wait_for_actions(namespaces: List[str], timeout_s: float) -> None:
    required_suffixes = ("TakeoffBehavior", "GoToBehavior", "LandBehavior")
    deadline = time.time() + float(timeout_s)
    print("Waiting for required actions to appear for all drones...")
    while time.time() < deadline:
        try:
            out = subprocess.check_output(["ros2", "action", "list"], text=True)
        except Exception:
            time.sleep(1.0)
            continue
        ok = True
        for ns in namespaces:
            for suf in required_suffixes:
                key = f"/{ns}/{suf}"
                if key not in out:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            print("All required actions are available.")
            return
        time.sleep(1.0)
    raise TimeoutError("Required AS2 behaviour actions did not all appear")


# ensure-reach worker (unchanged from Antarctica)
def _uav_worker_wait_each_wp(
    ns: str, idx: int, drone: DroneInterface, path: np.ndarray, speed: float,
    frame_id: str, wp_settle_s: float, t0: float, seg_logs_out: List[Dict[str, Any]],

) -> None:
    last_xyz = None
    last_t = None
    cum = 0.0
    for k in range(len(path)):
        x, y, z = map(float, path[k])
        print(f"[{ns}] WP {k+1}/{len(path)} -> (x={x:.2f}, y={y:.2f}, z={z:.2f}) [wait=True]")
        t_cmd = time.perf_counter()
        ok = safe_go_to(drone, x, y, z, speed, frame_id, wait=True)
        t_done = time.perf_counter()
        seg_dist = 0.0 if last_xyz is None else float(np.linalg.norm(np.array([x, y, z]) - last_xyz))
        seg_dt = 0.0 if last_t is None else float(t_done - last_t)
        cum += seg_dist
        seg_speed = (seg_dist / seg_dt) if seg_dt > 1e-9 else 0.0
        seg_logs_out.append({
            "wp_idx": int(k + 1), "x": float(x), "y": float(y), "z": float(z),
            "cmd_time_s": float(t_cmd - t0), "done_time_s": float(t_done - t0),
            "seg_dist_m": float(seg_dist), "seg_dt_s": float(seg_dt),
            "seg_speed_mps": float(seg_speed), "cum_dist_m": float(cum), "ok": bool(ok),
        })
        last_xyz = np.array([x, y, z], dtype=float)
        last_t = t_done
        if wp_settle_s > 1e-6:
            time.sleep(float(wp_settle_s))


# Main
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deckga_pkl", default="deckga_quicknav_ros2/data/deckga_quicknav_output_serf_demo.pkl")
    ap.add_argument("--namespaces", default="drone0,drone1,drone2")
    ap.add_argument("--frame_id", default=DEFAULT_FRAME_ID)
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--wait_actions_s", type=float, default=49.0)
    ap.add_argument("--init_wait_s", type=float, default=5.0)
    ap.add_argument("--pre_arm_wait_s", type=float, default=0.0)
    ap.add_argument("--takeoff_settle_s", type=float, default=6.0)
    ap.add_argument("--takeoff_handover", choices=["natural", "stop"], default="natural",
                    help="natural: allow takeoff behaviour to finish after altitude reached; "
                         "stop: legacy explicit takeoff.stop() for A/B debugging")
    ap.add_argument("--skip_reached_waypoints", action=argparse.BooleanOptionalAction,
                    default=True, help="Skip route points already within arrival tolerance")
    ap.add_argument("--hover_handover", action=argparse.BooleanOptionalAction,
                    default=True, help="Attempt explicit AS2 hover reference after takeoff")
    ap.add_argument("--relative_test_route", action="store_true",
                    help="Translate a short test route so its first waypoint is this UAV's takeoff point; simulation diagnostics only")
    ap.add_argument("--goto_release_retry", action=argparse.BooleanOptionalAction, default=True,
                    help="On first rejected GoTo only, release TakeoffBehavior and retry once")
    ap.add_argument("--diagnose_goto", action="store_true",
                    help="Capture read-only ROS 2 action and pose diagnostics on GoTo rejection")
    # Takeoff anchored to the physics-confirmed resting elevation (module
    # docstring point 3), not "min_waypoint_z + margin" like Antarctica.
    ap.add_argument("--takeoff_base_z", type=float, default=PHYSICS_RESTING_ELEVATION,
                     help="Legacy argument, ignored: takeoff uses each measured starting pose")
    ap.add_argument("--takeoff_margin", type=float, default=3.0,
                     help="Relative takeoff climb above each drone home position")
    ap.add_argument("--takeoff_sequential", action="store_true")
    ap.add_argument("--first_wp_wait", action="store_true")
    ap.add_argument("--coord_mode", default="auto", choices=["auto", "original", "shifted"])
    ap.add_argument("--xy_scale", type=float, default=1.0)
    ap.add_argument("--xy_center_x", type=float, default=0.0)
    ap.add_argument("--xy_center_y", type=float, default=0.0)
    # SERF's 132x132m footprint (+/-66), \~6m safety margin in - module docstring point 4.
    ap.add_argument("--clamp_xy", action="store_true")
    ap.add_argument("--x_min", type=float, default=-49.0)
    ap.add_argument("--x_max", type=float, default=49.0)
    ap.add_argument("--y_min", type=float, default=-42.0)
    ap.add_argument("--y_max", type=float, default=42.0)
    # Pass-through by default - module docstring point 2.
    ap.add_argument("--zin_min", type=float, default=0.0)
    ap.add_argument("--zin_max", type=float, default=300.0)
    ap.add_argument("--zout_min", type=float, default=0.0)
    ap.add_argument("--zout_max", type=float, default=300.0)
    ap.add_argument("--z_base", type=float, default=0.0)
    ap.add_argument("--serf_height_origin", type=float, default=114.0, help="Real-world height reference of local SERF terrain")
    ap.add_argument("--arrival_tolerance", type=float, default=0.8)
    ap.add_argument("--arrival_timeout", type=float, default=180.0)
    ap.add_argument("--pose_stale_s", type=float, default=4.0)
    ap.add_argument("--log_dir", default="results_serf_csv", help="directory to write CSV logs")
    ap.add_argument("--run_tag", default="serf_demo", help="string tag included in output filenames")
    ap.add_argument("--use_sim_time", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ensure_reach", action="store_true",
                     help="Compatibility flag: each waypoint is verified from measured pose.")
    ap.add_argument("--wp_settle_s", type=float, default=0.0,
                     help="Extra settle sleep after each reached waypoint (only with --ensure_reach).")
    # Dry-run: load + transform + print, no rclpy/AS2 connection at all. Used
    # for the pre-flight verification pass (load real data, compute sane
    # commanded altitudes, confirm before ever touching a real drone).
    ap.add_argument("--dry_run", action="store_true",
                     help="Load, transform, and print planned waypoints/altitudes only - no ROS2/AS2 connection.")
    return ap

class PoseObserver:
    def __init__(self, namespaces, frame):
        self.frame = frame
        self.lock = threading.Lock()
        self.latest = {}
        self.node = Node('serf_mission_pose_observer')
        self.subs = []
        for ns in namespaces:
            self.subs.append(self.node.create_subscription(
                PoseStamped, f'/{ns}/self_localization/pose',
                lambda msg, ns=ns: self.on_pose(ns, msg), qos_profile_sensor_data))
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
    def on_pose(self, ns, msg):
        pos = msg.pose.position
        xyz = (float(pos.x), float(pos.y), float(pos.z))
        if all(map(math.isfinite, xyz)):
            with self.lock:
                self.latest[ns] = (time.monotonic(), msg.header.frame_id, xyz)
    def get(self, ns, stale_s):
        with self.lock:
            entry = self.latest.get(ns)
        if entry is None or time.monotonic() - entry[0] > stale_s:
            raise RuntimeError(f'{ns}: pose missing or stale')
        if entry[1] != self.frame:
            raise RuntimeError(f'{ns}: pose frame {entry[1]!r} != expected {self.frame!r}')
        return entry[2]
    def ready(self, ns, timeout, stale):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                return self.get(ns, stale)
            except RuntimeError:
                time.sleep(0.15)
        raise TimeoutError(f'{ns}: no fresh localization in frame {self.frame}')
    def wait_near(self, ns, target, tolerance, timeout, stale, abort):
        end = time.monotonic() + timeout
        stable_since = None
        while time.monotonic() < end:
            if abort.is_set():
                raise RuntimeError('Mission cancelled')
            p = self.get(ns, stale)
            dist = math.dist(p, target)
            if dist <= tolerance:
                if stable_since is None:
                    stable_since = time.monotonic()
                if time.monotonic() - stable_since >= 0.4:
                    return p
            else:
                stable_since = None
            time.sleep(0.12)
        raise TimeoutError(f'{ns}: timed out near {tuple(round(v,2) for v in target)}; '
                           f'last position={self.get(ns, stale)}')
    def close(self):
        self.executor.shutdown()
        self.thread.join(timeout=3)
        self.node.destroy_node()

def main():
    args = build_arg_parser().parse_args()
    namespaces = [n.strip() for n in args.namespaces.split(',') if n.strip()]
    if not namespaces or args.speed <= 0 or args.takeoff_margin <= 0 or args.arrival_timeout <= 0:
        raise ValueError('Require namespaces and positive speed, takeoff_margin, arrival_timeout')
    raw, offset = load_quicknav_pkl(args.deckga_pkl)
    if len(raw) < len(namespaces):
        raise ValueError(f'QuickNav has {len(raw)} paths for {len(namespaces)} UAVs')
    paths = transform_paths(raw[:len(namespaces)], offset, args.coord_mode,
                            args.xy_scale, args.xy_center_x, args.xy_center_y,
                            args.clamp_xy, args.x_min, args.x_max, args.y_min, args.y_max,
                            args.zin_min, args.zin_max, args.zout_min, args.zout_max, args.z_base)
    # SERF planner produces elevations around 118..145 m. Convert only once.
    zs = np.concatenate([p[:,2] for p in paths])
    if float(np.median(zs)) > 60.0:
        for path in paths:
            path[:,2] -= args.serf_height_origin
        print(f'[FRAME] Converted planner real elevation to Gazebo local Z: -{args.serf_height_origin} m')
    else:
        print('[FRAME] Waypoints already appear local; not applying a second Z offset')
    print_ranges(paths)
    if args.clamp_xy:
        print('[WARNING] --clamp_xy can distort planned trajectories. Clamped paths are not certified obstacle-free.', flush=True)
    for ns, path in zip(namespaces, paths):
        if not len(path) or not np.isfinite(path).all():
            raise ValueError(f'{ns}: invalid route')
        if (np.abs(path[:,0]) > 51.0).any() or (np.abs(path[:,1]) > 44.0).any():
            raise ValueError(f'{ns}: route exceeds loaded terrain footprint (x +/-51, y +/-44); '
                             'regenerate/transform route to the loaded world. No flight commanded.')
        if (path[:,2] < 0).any():
            raise ValueError(f'{ns}: negative local height in route')
    if args.dry_run:
        for ns, path in zip(namespaces, paths):
            print(f'[DRY RUN] {ns}: {len(path)} points, first={path[0]}, final={path[-1]}')
        return 0
    global rclpy, Node, SingleThreadedExecutor, qos_profile_sensor_data, PoseStamped, DroneInterface
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped
    from as2_python_api.drone_interface import DroneInterface
    rclpy.init()
    observer = None
    abort = threading.Event()  # reserved for operator-wide cancellation, not per-UAV faults
    try:
        observer = PoseObserver(namespaces, args.frame_id)
        # Each UAV independently initializes, arms, takes off, follows its path,
        # and lands. A failure in one thread NEVER sets another UAV's abort flag.
        # Simulation-only: independent execution is not collision avoidance.
        status = {ns: 'PENDING' for ns in namespaces}
        errors = {}
        logs = {}
        started = time.monotonic()
        result_lock = threading.Lock()

        def run_uav(ns, path):
            records = []
            drone = None
            stage = 'INIT'
            try:
                # No global action/pose barrier: one missing UAV cannot block others.
                wait_for_actions([ns], args.wait_actions_s)
                starting_pose = observer.ready(ns, 30.0, args.pose_stale_s)
                print(f'[POSE] {ns} home: {starting_pose}', flush=True)
                if not 0.0 <= starting_pose[2] <= 20.0:
                    raise RuntimeError(f'{ns}: invalid SERF spawn altitude {starting_pose[2]:.2f} m')
                if args.relative_test_route:
                    if len(path) > 12:
                        raise ValueError('--relative_test_route is for short test routes (up to 12 points) only')
                    origin = path[0].copy()
                    shift = np.array((starting_pose[0], starting_pose[1],
                                      starting_pose[2] + args.takeoff_margin)) - origin
                    path = path + shift
                    print(f'[TEST ROUTE] {ns}: translated test route by {shift.round(3)}; '
                          f'first waypoint={path[0].round(3)}', flush=True)
                drone = make_drone_interface(ns, True, args.verbose)
                time.sleep(max(0.0, args.init_wait_s))

                stage = 'ARM'
                print(f'[ARM] {ns}', flush=True)
                safe_offboard_arm(drone)
                time.sleep(max(0.0, args.pre_arm_wait_s))

                stage = 'TAKEOFF'
                print(f'[TAKEOFF] {ns}: relative climb {args.takeoff_margin:.2f} m', flush=True)
                # Do not wait inside DroneInterface.takeoff; its blocking API
                # previously held the sequence even when the pose reached target.
                safe_takeoff(drone, args.takeoff_margin, False)
                target = (starting_pose[0], starting_pose[1],
                          starting_pose[2] + args.takeoff_margin)
                observer.wait_near(ns, target, args.arrival_tolerance,
                                   args.arrival_timeout, args.pose_stale_s, abort)
                print(f'[TAKEOFF REACHED] {ns}: {target}', flush=True)
                stage = 'TAKEOFF_HANDOVER'
                if args.takeoff_handover == 'stop':
                    print(f'[TAKEOFF STOP] {ns}: legacy explicit stop requested', flush=True)
                    checked_result('takeoff.stop', drone.takeoff.stop())
                else:
                    print(f'[TAKEOFF NATURAL] {ns}: no stop() call; allowing the takeoff '
                          'behaviour to finish on its own', flush=True)
                # If TakeoffBehavior does not yield naturally, request a position
                # hold through the installed AS2 API where available.
                if args.hover_handover:
                    request_hover_handover(drone, ns)
                time.sleep(max(0.0, args.takeoff_settle_s))
                print(f'[TAKEOFF HANDOVER] {ns}: mode={args.takeoff_handover}; '
                      f'position={observer.get(ns, args.pose_stale_s)}', flush=True)

                stage = 'WAYPOINT'
                previous = observer.get(ns, args.pose_stale_s)
                for k, xyz in enumerate(path):
                    x, y, z = (float(v) for v in xyz)
                    # Initial route points often repeat the takeoff/home location.
                    # Do not compete with the takeoff behaviour by re-commanding it.
                    current = observer.get(ns, args.pose_stale_s)
                    if args.skip_reached_waypoints and math.dist(current, (x, y, z)) <= args.arrival_tolerance:
                        print(f'[{ns}] WP {k+1}/{len(path)} ALREADY REACHED '
                              f'(distance={math.dist(current, (x, y, z)):.2f}m) — skipping GoTo', flush=True)
                        records.append([k+1, x, y, z, time.monotonic()-started,
                                        math.dist(previous, current), *current, True])
                        previous = current
                        continue
                    print(f'[{ns}] WP {k+1}/{len(path)} -> ({x:.2f},{y:.2f},{z:.2f})', flush=True)
                    # Nonblocking goal submission, measured-pose confirmation.
                    try:
                        safe_go_to(drone, x, y, z, args.speed, args.frame_id, False)
                    except Exception as goto_error:
                        # An accepted takeoff request is NOT evidence that the
                        # TakeoffBehavior action has finished. For the first
                        # rejected waypoint only, attempt an explicit release.
                        if args.goto_release_retry and k <= 1:
                            print(f'[GOTO HANDOVER RETRY] {ns}: initial goal rejected; '
                                  'releasing TakeoffBehavior and retrying once', flush=True)
                            try:
                                stop_result = drone.takeoff.stop()
                                print(f'[GOTO HANDOVER RETRY] takeoff.stop()={stop_result!r}', flush=True)
                            except Exception as release_error:
                                print(f'[GOTO HANDOVER RETRY] stop could not confirm release: '
                                      f'{type(release_error).__name__}: {release_error}', flush=True)
                            time.sleep(2.0)
                            try:
                                safe_go_to(drone, x, y, z, args.speed, args.frame_id, False)
                                print(f'[GOTO HANDOVER RETRY] {ns}: GoTo accepted on retry', flush=True)
                                goto_error = None
                            except Exception as retry_error:
                                goto_error = retry_error
                        if goto_error is not None:
                            if args.diagnose_goto:
                                report_goto_rejection(ns, drone, observer, args.pose_stale_s,
                                                      f'WP {k+1}/{len(path)} target={(x,y,z)}',
                                                      goto_error)
                            raise goto_error
                    actual = observer.wait_near(ns, (x, y, z), args.arrival_tolerance,
                                                args.arrival_timeout, args.pose_stale_s, abort)
                    records.append([k+1, x, y, z, time.monotonic()-started,
                                    math.dist(previous, actual), *actual, True])
                    previous = actual
                    print(f'[{ns}] WP {k+1} REACHED', flush=True)
                    time.sleep(max(0.0, args.wp_settle_s))

                stage = 'LAND'
                safe_land(drone, False)
                with result_lock:
                    status[ns] = 'COMPLETE_LAND_COMMANDED'
                print(f'[UAV COMPLETE] {ns}: route reached; landing requested', flush=True)
            except Exception as exc:
                message = f'{stage}: {type(exc).__name__}: {exc}'
                with result_lock:
                    errors[ns] = message
                    status[ns] = f'FAILED_{stage}'
                print(f'[UAV FAILED] {ns}: {message}; other UAVs continuing',
                      file=sys.stderr, flush=True)
                # Do not blindly land or disarm a vehicle over uncertain terrain.
                # Operator must handle a failed vehicle individually.
            finally:
                with result_lock:
                    logs[ns] = records
                if drone is not None:
                    try:
                        drone.shutdown()
                    except Exception:
                        pass

        threads = [threading.Thread(target=run_uav, args=(ns, path),
                                    name=f'serf_{ns}', daemon=False)
                   for ns, path in zip(namespaces, paths)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        ensure_dir(args.log_dir)
        tag = now_tag()
        for ns in namespaces:
            write_csv(os.path.join(args.log_dir,
                      f'run_{args.run_tag}_{tag}_{ns}_segments.csv'),
                      ['wp_idx', 'x', 'y', 'z', 'time_s', 'actual_segment_m',
                       'actual_x', 'actual_y', 'actual_z', 'reached'], logs.get(ns, []))
        write_csv(os.path.join(args.log_dir, f'run_{args.run_tag}_{tag}_status.csv'),
                  ['uav', 'status', 'error'],
                  [[ns, status[ns], errors.get(ns, '')] for ns in namespaces])
        for ns in namespaces:
            print(f'[RESULT] {ns}: {status[ns]} {errors.get(ns, "")}', flush=True)
        if errors:
            print('[MISSION PARTIAL FAILURE] Independent UAVs finished; see individual results.',
                  file=sys.stderr, flush=True)
            return 1
        print('[SUCCESS] All routes reached; land requests sent (landing not independently confirmed).',
              flush=True)
        return 0
    except BaseException as exc:
        print(f'[MISSION FAILED] {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        abort.set()
        # No blind landing in terrain: use operator to inspect UAV state.
        return 1
    finally:
        if observer is not None:
            observer.close()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'[SETUP FAILED] {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(1)




