#!/usr/bin/env python3
"""
rviz_serf_marker_node.py

RViz visualization for the fireweed_serf SERF demo - adapted from
ROS2_MultiUAV_3D's deckga_ros2/rviz_paths_node_antarctica.py, with the same
deliberate differences as deckga_serf_execute.py (see that file's module
docstring for the full reasoning):

1. Loads 'quicknav_paths' (post-avoidance), NOT 'deckga_paths' - Antarctica's
   RViz node never had obstacles to show. Also renders obstacle CUBE markers
   (adapted from QCR's own rviz_deckga_quicknav_marker_node.py), since seeing
   the real digitized trees is the whole point of this demo.

2. Transform defaults are IDENTICAL to deckga_serf_execute.py's defaults
   (xy_scale=1.0, pass-through zin/zout/z_base), not a separate, DIFFERENT
   set of defaults the way Antarctica's own RViz node has (its xy_scale=0.30
   vs the execute script's 1.0, zin/zout values differ too) - that mismatch
   only works if both are always invoked with explicit matching CLI args
   overriding the defaults; matching the defaults here avoids relying on
   that being remembered every time.

3. Obstacles are rendered ANISOTROPIC (footprint_half_extent for X/Y, height
   half-extent for Z) for ground-anchored obstacles, matching
   obstacles_serf_demo's actual schema - not the isotropic-only cube
   QCR's older rviz_deckga_quicknav_marker_node.py assumed.

Publishes MarkerArray: LINE_STRIP per UAV path, SPHERE at each UAV's start,
CUBE per obstacle.
"""

import argparse
import os
import pickle
from typing import List, Tuple

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy

from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

DEFAULT_FRAME_ID = "earth"


def load_quicknav_pkl(pkl_path: str):
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"PKL not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if "quicknav_paths" not in data:
        raise KeyError(f"'quicknav_paths' missing. keys={list(data.keys())}")
    paths = [np.array(p, dtype=float) for p in data["quicknav_paths"]]
    offset = np.array(data.get("offset_used", [0.0, 0.0, 0.0]), dtype=float).reshape(3,)

    obstacle_xyz = np.asarray(data.get("obstacle_xyz", np.zeros((0, 3))), dtype=float)
    obs_size = np.asarray(data.get("obs_size", np.zeros((0,))), dtype=float)
    obs_footprint = np.asarray(data.get("obs_footprint_size", np.zeros((0,))), dtype=float)
    obs_anchored = np.asarray(data.get("obs_ground_anchored", np.zeros((0,), dtype=bool)), dtype=bool)

    return paths, offset, obstacle_xyz, obs_size, obs_footprint, obs_anchored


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

        rel_z = map_range(q[:, 2], float(zin_min), float(zin_max), float(zout_min), float(zout_max))
        q[:, 2] = rel_z + float(z_base)
        out.append(q)

    return out


def color_for(i: int):
    palette = [
        (1.0, 0.0, 0.0, 1.0), (0.0, 0.8, 0.0, 1.0), (0.0, 0.2, 1.0, 1.0),
        (1.0, 0.5, 0.0, 1.0), (0.7, 0.0, 1.0, 1.0), (0.0, 1.0, 1.0, 1.0),
    ]
    return palette[i % len(palette)]


class SerfDemoRviz(Node):
    def __init__(self, args):
        super().__init__("deckga_rviz_serf_demo")

        self.frame_id = args.frame_id
        # TRANSIENT_LOCAL on top of the existing 2Hz timer (see on_timer/self.timer below) -
        # not an either/or. The timer alone already makes launch order mostly moot (a late
        # RViz subscriber gets the next marker array within 1/rate_hz seconds regardless of
        # when it connects), but transient-local removes even that worst-case wait: a late
        # subscriber gets the LAST published message immediately on connect, same as a
        # latched topic in ROS1. Depth 1 is enough since every published MarkerArray is a
        # full, self-contained snapshot (not an incremental update) - only the most recent
        # one is ever meaningful to a new subscriber.
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub = self.create_publisher(MarkerArray, args.topic, qos)

        raw_paths, offset_used, obstacle_xyz, obs_size, obs_footprint, obs_anchored = \
            load_quicknav_pkl(args.quicknav_pkl)
        raw_paths = raw_paths[: args.num_uavs]

        self.paths_m = transform_paths(
            raw_paths, offset_used=offset_used, coord_mode=args.coord_mode,
            xy_scale=args.xy_scale, xy_center_x=args.xy_center_x, xy_center_y=args.xy_center_y,
            clamp_xy=args.clamp_xy, x_min=args.x_min, x_max=args.x_max, y_min=args.y_min, y_max=args.y_max,
            zin_min=args.zin_min, zin_max=args.zin_max, zout_min=args.zout_min, zout_max=args.zout_max,
            z_base=args.z_base,
        )

        # Obstacles: NOT scaled/transformed the same way as paths - like QCR's own
        # rviz_deckga_quicknav_marker_node.py, obstacle_xyz is already in the same
        # real/original coordinate frame (no offset_used shift was ever applied to
        # obstacles - see data/obstacles/obstacles_serf_v2.pkl, built directly in
        # world XY/Z, not through DECK-GA's internal shift_to_positive()). With
        # xy_scale=1.0 this is moot anyway (identity), but kept explicit rather
        # than silently assumed.
        self.obstacle_xyz = obstacle_xyz
        self.obs_size = obs_size
        self.obs_footprint = obs_footprint
        self.obs_anchored = obs_anchored

        self.line_width = float(args.line_width)
        self.wp_scale = float(args.wp_scale)
        self.rate_hz = float(args.rate_hz)

        self.get_logger().info(
            f"Loaded {len(self.paths_m)} UAV paths, {len(self.obstacle_xyz)} obstacles "
            f"({int(np.sum(self.obs_anchored))} ground-anchored)"
        )

        self.timer = self.create_timer(1.0 / self.rate_hz, self.on_timer)

    def _path_markers(self, now) -> List[Marker]:
        markers = []
        for i, p in enumerate(self.paths_m):
            if len(p) == 0:
                continue
            r, g, b, a = color_for(i)

            line = Marker()
            line.header.frame_id = self.frame_id
            line.header.stamp = now
            line.ns = f"serf_path_uav_{i}"
            line.id = 100 + i
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.scale.x = self.line_width
            line.color.r, line.color.g, line.color.b, line.color.a = r, g, b, a
            for row in p:
                pt = Point()
                pt.x, pt.y, pt.z = map(float, row)
                line.points.append(pt)
            markers.append(line)

            start = Marker()
            start.header.frame_id = self.frame_id
            start.header.stamp = now
            start.ns = f"serf_start_uav_{i}"
            start.id = 200 + i
            start.type = Marker.SPHERE
            start.action = Marker.ADD
            start.scale.x = start.scale.y = start.scale.z = self.wp_scale
            start.color.r, start.color.g, start.color.b, start.color.a = r, g, b, 1.0
            start.pose.position.x = float(p[0, 0])
            start.pose.position.y = float(p[0, 1])
            start.pose.position.z = float(p[0, 2])
            markers.append(start)
        return markers

    def _obstacle_markers(self, now) -> List[Marker]:
        markers = []
        for i in range(len(self.obstacle_xyz)):
            anchored = bool(self.obs_anchored[i]) if i < len(self.obs_anchored) else False
            height_half = float(self.obs_size[i])
            if anchored and i < len(self.obs_footprint):
                fp_half = float(self.obs_footprint[i])
            else:
                fp_half = height_half  # isotropic fallback for any non-anchored obstacle

            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = now
            m.ns = "serf_obstacles"
            m.id = 300 + i
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = float(self.obstacle_xyz[i, 0])
            m.pose.position.y = float(self.obstacle_xyz[i, 1])
            m.pose.position.z = float(self.obstacle_xyz[i, 2])
            m.scale.x = 2.0 * fp_half
            m.scale.y = 2.0 * fp_half
            m.scale.z = 2.0 * height_half
            m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.55, 0.1, 0.55  # translucent green = vegetation
            markers.append(m)
        return markers

    def on_timer(self):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()
        ma.markers.extend(self._path_markers(now))
        ma.markers.extend(self._obstacle_markers(now))
        self.pub.publish(ma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quicknav_pkl", default="deckga_quicknav_ros2/data/deckga_quicknav_output_serf_demo.pkl")
    ap.add_argument("--num_uavs", type=int, default=3)
    ap.add_argument("--frame_id", default=DEFAULT_FRAME_ID)
    ap.add_argument("--topic", default="/deckga/serf_demo_markers")

    ap.add_argument("--coord_mode", default="auto", choices=["auto", "original", "shifted"])

    # Identical defaults to deckga_serf_execute.py - see module docstring point 2.
    ap.add_argument("--xy_scale", type=float, default=1.0)
    ap.add_argument("--xy_center_x", type=float, default=0.0)
    ap.add_argument("--xy_center_y", type=float, default=0.0)

    ap.add_argument("--clamp_xy", action="store_true")
    ap.add_argument("--x_min", type=float, default=-60.0)
    ap.add_argument("--x_max", type=float, default=60.0)
    ap.add_argument("--y_min", type=float, default=-60.0)
    ap.add_argument("--y_max", type=float, default=60.0)

    ap.add_argument("--zin_min", type=float, default=0.0)
    ap.add_argument("--zin_max", type=float, default=300.0)
    ap.add_argument("--zout_min", type=float, default=0.0)
    ap.add_argument("--zout_max", type=float, default=300.0)
    ap.add_argument("--z_base", type=float, default=0.0)

    ap.add_argument("--line_width", type=float, default=0.18)
    ap.add_argument("--wp_scale", type=float, default=0.35)
    ap.add_argument("--rate_hz", type=float, default=2.0)

    args = ap.parse_args()

    rclpy.init()
    node = None
    try:
        node = SerfDemoRviz(args)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
