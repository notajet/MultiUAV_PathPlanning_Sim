#!/usr/bin/env python3

"""
Taj Foley
EGH490 Multi-UAV Path Planning

Real-time inter-UAV separation monitor.

Measures pairwise UAV separation from Aerostack2 localisation
topics and records:
    - continuous separation data
    - warning separation breaches
    - critical separation breaches
"""

import argparse
import csv
import math
from datetime import datetime
from itertools import combinations
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped


class SeparationMonitor(Node):

    def __init__(
        self,
        namespaces,
        warning_distance,
        critical_distance,
        output_dir,
        sample_rate
    ):
        super().__init__("separation_monitor")

        self.namespaces = namespaces
        self.warning_distance = warning_distance
        self.critical_distance = critical_distance

        self.positions = {}
        self.previous_states = {}

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.separation_file = self.output_dir / "separation.csv"
        self.breach_file = self.output_dir / "separation_breaches.csv"

        # Continuous separation CSV
        with open(self.separation_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "uav_1",
                "uav_2",
                "distance_m",
                "status"
            ])

        # Breach event CSV
        with open(self.breach_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "uav_1",
                "uav_2",
                "distance_m",
                "event"
            ])

        # Keep subscription references alive for every UAV.
        self._pose_subscriptions = []

        for namespace in namespaces:

            topic = f"/{namespace}/self_localization/pose"

            subscription = self.create_subscription(
                PoseStamped,
                topic,
                lambda msg, ns=namespace: self.pose_callback(ns, msg),
                qos_profile_sensor_data
            )

            self._pose_subscriptions.append(subscription)

            self.get_logger().info(
                f"Monitoring {namespace}: {topic}"
            )

        self.timer = self.create_timer(
            1.0 / sample_rate,
            self.calculate_separation
        )

        self.get_logger().info(
            f"Warning separation: {warning_distance:.2f} m"
        )

        self.get_logger().info(
            f"Critical separation: {critical_distance:.2f} m"
        )

        self.get_logger().info(
            f"Logging to: {self.output_dir}"
        )

    def pose_callback(self, namespace, msg):
        """
        Store the latest position received for each UAV.
        """

        self.positions[namespace] = (
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        )

    def calculate_separation(self):
        """
        Calculate pairwise 3D separation between all UAVs.
        """

        # Wait until at least two UAVs have supplied a position.
        if len(self.positions) < 2:
            return

        timestamp = datetime.now().isoformat(
            timespec="milliseconds"
        )

        for uav1, uav2 in combinations(self.namespaces, 2):

            if uav1 not in self.positions:
                continue

            if uav2 not in self.positions:
                continue

            p1 = self.positions[uav1]
            p2 = self.positions[uav2]

            distance = math.sqrt(
                (p1[0] - p2[0]) ** 2 +
                (p1[1] - p2[1]) ** 2 +
                (p1[2] - p2[2]) ** 2
            )

            if distance <= self.critical_distance:
                status = "CRITICAL"

            elif distance <= self.warning_distance:
                status = "WARNING"

            else:
                status = "SAFE"

            self.log_continuous(
                timestamp,
                uav1,
                uav2,
                distance,
                status
            )

            pair = (uav1, uav2)

            previous_state = self.previous_states.get(
                pair,
                "SAFE"
            )

            if status != previous_state:

                self.log_event(
                    timestamp,
                    uav1,
                    uav2,
                    distance,
                    f"{previous_state}_TO_{status}"
                )

                if status == "WARNING":

                    self.get_logger().warning(
                        f"SEPARATION WARNING: "
                        f"{uav1} <-> {uav2} = "
                        f"{distance:.2f} m"
                    )

                elif status == "CRITICAL":

                    self.get_logger().warning(
                        f"CRITICAL SEPARATION BREACH: "
                        f"{uav1} <-> {uav2} = "
                        f"{distance:.2f} m"
                    )

                elif status == "SAFE":

                    self.get_logger().info(
                        f"Separation restored: "
                        f"{uav1} <-> {uav2} = "
                        f"{distance:.2f} m"
                    )

            self.previous_states[pair] = status

    def log_continuous(
        self,
        timestamp,
        uav1,
        uav2,
        distance,
        status
    ):
        """
        Append continuous separation data to separation.csv.
        """

        with open(
            self.separation_file,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                timestamp,
                uav1,
                uav2,
                f"{distance:.3f}",
                status
            ])

    def log_event(
        self,
        timestamp,
        uav1,
        uav2,
        distance,
        event
    ):
        """
        Append separation state changes to separation_breaches.csv.
        """

        with open(
            self.breach_file,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                timestamp,
                uav1,
                uav2,
                f"{distance:.3f}",
                event
            ])


def main():

    parser = argparse.ArgumentParser(
        description="Multi-UAV separation monitor"
    )

    parser.add_argument(
        "--namespaces",
        nargs="+",
        default=[
            "drone0",
            "drone1",
            "drone2"
        ],
        help="UAV namespaces to monitor"
    )

    parser.add_argument(
        "--warning",
        type=float,
        default=5.0,
        help="Warning separation distance (m)"
    )

    parser.add_argument(
        "--critical",
        type=float,
        default=3.0,
        help="Critical separation distance (m)"
    )

    parser.add_argument(
        "--output_dir",
        default="runs/separation",
        help="Directory for output CSV files"
    )

    parser.add_argument(
        "--rate",
        type=float,
        default=10.0,
        help="Separation analysis rate in Hz"
    )

    args = parser.parse_args()

    rclpy.init()

    node = SeparationMonitor(
        args.namespaces,
        args.warning,
        args.critical,
        args.output_dir,
        args.rate
    )

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()