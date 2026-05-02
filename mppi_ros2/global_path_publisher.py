"""
global_path_publisher.py
Loads a raceline CSV (x, y, speed_mps), computes yaw from tangents, rescales
the speed profile from [csv_min, csv_max] → [speed_min, speed_max] (set in
config), and publishes a rolling N/8 window ahead of the car at 10 Hz.

Parameters
──────────
csv_path        : path to raceline CSV
frame_id        : tf frame (default "map")
publish_rate_hz : window publish rate (default 10 Hz)
odom_topic      : odometry topic (default /ego_racecar/odom)
speed_min       : target minimum speed [m/s]  — maps to slowest CSV waypoint
speed_max       : target maximum speed [m/s]  — maps to fastest CSV waypoint

CSV format (no header):
    x_m , y_m , speed_mps
"""

from __future__ import annotations
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy,
                        ReliabilityPolicy, HistoryPolicy)

from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32MultiArray


# ─────────────────────────────────────────────────────────────────────────────
# Pure helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_raceline(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns xy (N, 2) float32, speeds (N,) float32."""
    data = np.loadtxt(csv_path, delimiter=',', dtype=np.float32)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"Expected [x, y, speed] CSV, got shape {data.shape}")
    xy, speeds = data[:, :2], data[:, 2]
    # Drop duplicate closing point
    if np.linalg.norm(xy[-1] - xy[0]) < 1e-4:
        xy, speeds = xy[:-1], speeds[:-1]
    return xy, speeds


def remap_speeds(
    speeds: np.ndarray,
    speed_min: float,
    speed_max: float,
) -> np.ndarray:
    """
    Linearly remap speeds from their native CSV range [csv_min, csv_max]
    to [speed_min, speed_max], preserving the profile shape exactly.

    Example — CSV has range [2.63, 9.70], config sets speed_min=1.5, speed_max=6.0:
      slowest corner : 2.63 → 1.5 m/s
      fastest straight: 9.70 → 6.0 m/s
      everything else : interpolated proportionally
    """
    csv_min = float(speeds.min())
    csv_max = float(speeds.max())
    span    = csv_max - csv_min

    if span < 1e-6:
        # Flat profile — map to midpoint of target range
        return np.full_like(speeds, (speed_min + speed_max) * 0.5, dtype=np.float32)

    scaled = speed_min + (speeds - csv_min) / span * (speed_max - speed_min)
    return scaled.astype(np.float32)


def compute_yaw_vectorised(xy: np.ndarray) -> np.ndarray:
    """Vectorised tangent yaw for a closed loop. xy: (N,2) → yaws (N,)"""
    next_xy = np.roll(xy, -1, axis=0)
    return np.arctan2(next_xy[:, 1] - xy[:, 1],
                      next_xy[:, 0] - xy[:, 0]).astype(np.float32)


def build_poses(xy: np.ndarray, yaws: np.ndarray,
                frame_id: str) -> list[PoseStamped]:
    """Pre-build all PoseStamped objects once at startup."""
    poses = []
    for i in range(len(xy)):
        ps = PoseStamped()
        ps.header.frame_id = frame_id
        ps.pose.position.x = float(xy[i, 0])
        ps.pose.position.y = float(xy[i, 1])
        ps.pose.position.z = 0.0
        half = float(yaws[i]) * 0.5
        ps.pose.orientation.z = math.sin(half)
        ps.pose.orientation.w = math.cos(half)
        poses.append(ps)
    return poses


# ─────────────────────────────────────────────────────────────────────────────
# Node
# ─────────────────────────────────────────────────────────────────────────────

class GlobalPathPublisher(Node):

    def __init__(self):
        super().__init__("global_path_publisher")

        self.declare_parameter("csv_path",        "")
        self.declare_parameter("frame_id",        "map")
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("mode",            "simulation")
        self.declare_parameter("odom_topic",      "/ego_racecar/odom")
        self.declare_parameter("pose_topic",      "/pf/viz/inferred_pose")
        self.declare_parameter("speed_min",        1.5)   # m/s — mapped to slowest waypoint
        self.declare_parameter("speed_max",        6.0)   # m/s — mapped to fastest waypoint

        csv_path  = self.get_parameter("csv_path").value
        frame_id  = self.get_parameter("frame_id").value
        rate_hz   = float(self.get_parameter("publish_rate_hz").value)
        mode      = self.get_parameter("mode").value
        odom_top  = self.get_parameter("odom_topic").value
        pose_top  = self.get_parameter("pose_topic").value
        speed_min = float(self.get_parameter("speed_min").value)
        speed_max = float(self.get_parameter("speed_max").value)

        if speed_min >= speed_max:
            raise ValueError(f"speed_min ({speed_min}) must be < speed_max ({speed_max})")
        if not csv_path or not os.path.isfile(csv_path):
            self.get_logger().fatal(f"csv_path invalid: '{csv_path}'")
            raise FileNotFoundError(csv_path)

        # ── Load & scale ─────────────────────────────────────────────────────
        xy, raw_speeds = load_raceline(csv_path)
        yaws           = compute_yaw_vectorised(xy)
        scaled_speeds  = remap_speeds(raw_speeds, speed_min, speed_max)

        self._N = len(xy)
        self._W = max(self._N // 8, 20)

        self.get_logger().info(
            f"Raceline: {self._N} pts  window={self._W}  "
            f"CSV speed [{raw_speeds.min():.2f}, {raw_speeds.max():.2f}] m/s  "
            f"→ target [{scaled_speeds.min():.2f}, {scaled_speeds.max():.2f}] m/s  "
            f"@ {rate_hz:.0f} Hz"
        )

        self._xy     = xy             # (N, 2) for nearest-index lookup
        self._speeds = scaled_speeds  # (N,)   already remapped

        self._all_poses = build_poses(xy, yaws, frame_id)
        self._frame_id  = frame_id

        self._car_xy = np.array([xy[0, 0], xy[0, 1]], dtype=np.float32)
        self._nn_idx = 0

        # ── QoS ─────────────────────────────────────────────────────────────
        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)

        self._path_pub  = self.create_publisher(Path,              "/global_path",  latched_qos)
        self._speed_pub = self.create_publisher(Float32MultiArray, "/global_speed", latched_qos)

        if mode == "hardware":
            self.create_subscription(PoseStamped, pose_top, self._pose_cb, sensor_qos)
            pose_log = pose_top
        else:
            self.create_subscription(Odometry, odom_top, self._odom_cb, sensor_qos)
            pose_log = odom_top
        self.create_timer(1.0 / rate_hz, self._publish_window)

        self.get_logger().info(f"GlobalPathPublisher ready ✓ mode={mode} pose={pose_log}")

    # ── Odom callback: update nearest-index in a local band ─────────────────

    def _odom_cb(self, msg: Odometry):
        self._car_xy[:] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self._update_nearest_index()

    def _pose_cb(self, msg: PoseStamped):
        self._car_xy[:] = [msg.pose.position.x, msg.pose.position.y]
        self._update_nearest_index()

    def _update_nearest_index(self):

        band = 30
        lo   = (self._nn_idx - band) % self._N
        hi   = (self._nn_idx + band) % self._N

        if lo < hi:
            seg      = self._xy[lo:hi]
            local_nn = int(np.argmin(np.sum((seg - self._car_xy) ** 2, axis=1)))
            self._nn_idx = lo + local_nn
        else:
            seg = np.concatenate([self._xy[lo:], self._xy[:hi]], axis=0)
            local_nn = int(np.argmin(np.sum((seg - self._car_xy) ** 2, axis=1)))
            self._nn_idx = (lo + local_nn) % self._N

    # ── Publish rolling window ────────────────────────────────────────────────

    def _publish_window(self):
        now     = self.get_clock().now().to_msg()
        indices = [(self._nn_idx + i) % self._N for i in range(self._W)]

        path_msg              = Path()
        path_msg.header.stamp = now
        path_msg.header.frame_id = self._frame_id

        speed_data: list[float] = []
        for idx in indices:
            ps = self._all_poses[idx]
            ps.header.stamp = now
            path_msg.poses.append(ps)
            speed_data.append(float(self._speeds[idx]))

        speed_msg      = Float32MultiArray()
        speed_msg.data = speed_data

        self._path_pub.publish(path_msg)
        self._speed_pub.publish(speed_msg)


# ─────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = GlobalPathPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
