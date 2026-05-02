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
from sensor_msgs.msg import LaserScan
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


def yaw_from_quaternion(q) -> float:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return math.atan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))


def parse_csv_paths(csv_path: str, trajectory_csv_paths: str) -> list[str]:
    """
    Keep the old single-csv launch flow, while allowing multiple trajectories.
    trajectory_csv_paths is a comma-separated string so it is easy to pass from
    YAML or the command line.
    """
    raw_paths: list[str] = []
    if trajectory_csv_paths:
        raw_paths.extend(p.strip() for p in trajectory_csv_paths.split(","))
    elif csv_path:
        raw_paths.append(csv_path.strip())
    return [p for p in raw_paths if p]


def make_trajectory(csv_path: str, frame_id: str, speed_min: float, speed_max: float) -> dict:
    xy, raw_speeds = load_raceline(csv_path)
    yaws           = compute_yaw_vectorised(xy)
    scaled_speeds  = remap_speeds(raw_speeds, speed_min, speed_max)
    return {
        "name": os.path.basename(csv_path),
        "path": csv_path,
        "xy": xy,
        "speeds": scaled_speeds,
        "raw_speeds": raw_speeds,
        "poses": build_poses(xy, yaws, frame_id),
    }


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
        self.declare_parameter("scan_topic",      "/scan")
        self.declare_parameter("speed_min",        1.5)   # m/s — mapped to slowest waypoint
        self.declare_parameter("speed_max",        6.0)   # m/s — mapped to fastest waypoint
        self.declare_parameter("trajectory_csv_paths", "")
        self.declare_parameter("trajectory_block_radius", 0.35)
        self.declare_parameter("trajectory_obstacle_max_range", 8.0)
        self.declare_parameter("trajectory_obstacle_max_age", 0.5)
        self.declare_parameter("trajectory_obstacle_min_points", 1)
        self.declare_parameter("trajectory_switch_log_period", 1.0)
        self.declare_parameter("trajectory_relocalize_distance", 2.0)

        csv_path             = str(self.get_parameter("csv_path").value)
        trajectory_csv_paths = str(self.get_parameter("trajectory_csv_paths").value)
        frame_id             = str(self.get_parameter("frame_id").value)
        rate_hz              = float(self.get_parameter("publish_rate_hz").value)
        mode                 = str(self.get_parameter("mode").value)
        odom_top             = str(self.get_parameter("odom_topic").value)
        pose_top             = str(self.get_parameter("pose_topic").value)
        scan_top             = str(self.get_parameter("scan_topic").value)
        speed_min            = float(self.get_parameter("speed_min").value)
        speed_max            = float(self.get_parameter("speed_max").value)
        csv_paths            = parse_csv_paths(csv_path, trajectory_csv_paths)

        if speed_min >= speed_max:
            raise ValueError(f"speed_min ({speed_min}) must be < speed_max ({speed_max})")
        if not csv_paths:
            self.get_logger().fatal("No trajectory CSV configured. Set csv_path or trajectory_csv_paths.")
            raise FileNotFoundError("csv_path")
        for path in csv_paths:
            if not os.path.isfile(path):
                self.get_logger().fatal(f"trajectory CSV invalid: '{path}'")
                raise FileNotFoundError(path)

        # ── Load & scale ─────────────────────────────────────────────────────
        self._trajectories = [
            make_trajectory(path, frame_id, speed_min, speed_max)
            for path in csv_paths
        ]
        self._frame_id = frame_id
        self._W = max(min(len(t["xy"]) for t in self._trajectories) // 8, 20)

        first_xy = self._trajectories[0]["xy"]
        self._car_xy = np.array([first_xy[0, 0], first_xy[0, 1]], dtype=np.float32)
        self._car_yaw = 0.0
        self._selected_traj_idx = 0
        self._selection_initialized = False
        self._nn_indices = [0 for _ in self._trajectories]
        self._index_initialized = [False for _ in self._trajectories]
        self._obstacle_xy = np.empty((0, 2), dtype=np.float32)
        self._last_scan_time = -1.0
        self._last_switch_log = 0.0

        for i, traj in enumerate(self._trajectories):
            raw_speeds = traj["raw_speeds"]
            speeds     = traj["speeds"]
            self.get_logger().info(
                f"Trajectory {i}: {traj['name']}  pts={len(traj['xy'])}  window={self._W}  "
                f"CSV speed [{raw_speeds.min():.2f}, {raw_speeds.max():.2f}] m/s  "
                f"-> target [{speeds.min():.2f}, {speeds.max():.2f}] m/s")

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
        self.create_subscription(LaserScan, scan_top, self._scan_cb, sensor_qos)
        self.create_timer(1.0 / rate_hz, self._publish_window)

        self.get_logger().info(
            f"GlobalPathPublisher ready: mode={mode} pose={pose_log} scan={scan_top} "
            f"trajectories={len(self._trajectories)}")

    # ── Odom callback: update nearest-index in a local band ─────────────────

    def _odom_cb(self, msg: Odometry):
        self._car_xy[:] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self._car_yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self._update_nearest_indices()

    def _pose_cb(self, msg: PoseStamped):
        self._car_xy[:] = [msg.pose.position.x, msg.pose.position.y]
        self._car_yaw = yaw_from_quaternion(msg.pose.orientation)
        self._update_nearest_indices()

    def _scan_cb(self, msg: LaserScan):
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        if ranges.size == 0:
            return

        max_range = min(float(self.get_parameter("trajectory_obstacle_max_range").value),
                        float(msg.range_max))
        angles = msg.angle_min + np.arange(ranges.size, dtype=np.float32) * msg.angle_increment
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= max_range)
        if not np.any(valid):
            self._obstacle_xy = np.empty((0, 2), dtype=np.float32)
            self._last_scan_time = self.get_clock().now().nanoseconds * 1e-9
            return

        x_local = ranges[valid] * np.cos(angles[valid])
        y_local = ranges[valid] * np.sin(angles[valid])
        c = math.cos(self._car_yaw)
        s = math.sin(self._car_yaw)
        points = np.empty((x_local.size, 2), dtype=np.float32)
        points[:, 0] = self._car_xy[0] + c * x_local - s * y_local
        points[:, 1] = self._car_xy[1] + s * x_local + c * y_local
        self._obstacle_xy = points
        self._last_scan_time = self.get_clock().now().nanoseconds * 1e-9

    def _update_nearest_indices(self):
        for traj_idx, traj in enumerate(self._trajectories):
            xy = traj["xy"]
            if not self._index_initialized[traj_idx]:
                initial_idx = self._best_forward_local_index(xy)
                if initial_idx is None:
                    continue
                self._nn_indices[traj_idx] = initial_idx
                self._index_initialized[traj_idx] = True
                continue

            self._nn_indices[traj_idx] = self._nearest_index_in_band(
                xy, self._nn_indices[traj_idx])

    def _nearest_index_in_band(self, xy: np.ndarray, prev_idx: int) -> int:
        if self._forward_score_for_point(xy[prev_idx]) > self._relocalize_score_threshold():
            global_nn = self._best_forward_local_index(xy)
            return prev_idx if global_nn is None else global_nn

        band = 30
        n    = len(xy)
        lo   = (prev_idx - band) % n
        hi   = (prev_idx + band) % n

        if lo < hi:
            seg = xy[lo:hi]
            offset = lo
        else:
            seg = np.concatenate([xy[lo:], xy[:hi]], axis=0)
            offset = lo

        local_nn = self._best_forward_local_index(seg)
        if local_nn is not None:
            return (offset + local_nn) % n

        global_nn = self._best_forward_local_index(xy)
        return prev_idx if global_nn is None else global_nn

    def _car_frame_components(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = xy - self._car_xy
        c = math.cos(self._car_yaw)
        s = math.sin(self._car_yaw)
        x_forward = c * d[:, 0] + s * d[:, 1]
        y_left    = -s * d[:, 0] + c * d[:, 1]
        return x_forward, y_left

    def _best_forward_local_index(self, xy: np.ndarray) -> int | None:
        x_forward, y_left = self._car_frame_components(xy)
        ahead = x_forward >= 0.0
        if not np.any(ahead):
            return None

        # Prefer waypoints in front of the car; lateral alignment matters most,
        # with a small forward term so the window starts just ahead of the nose.
        score = y_left * y_left + 0.05 * x_forward * x_forward
        score = np.where(ahead, score, np.inf)
        return int(np.argmin(score))

    def _forward_score_for_point(self, xy: np.ndarray) -> float:
        x_forward, y_left = self._car_frame_components(xy[None, :])
        if x_forward[0] < 0.0:
            return float("inf")
        return float(y_left[0] * y_left[0] + 0.05 * x_forward[0] * x_forward[0])

    def _relocalize_score_threshold(self) -> float:
        dist = float(self.get_parameter("trajectory_relocalize_distance").value)
        return dist * dist

    def _trajectory_forward_score(self, traj_idx: int) -> float:
        xy = self._trajectories[traj_idx]["xy"]
        nn = self._nn_indices[traj_idx]
        return self._forward_score_for_point(xy[nn])

    def _window_indices(self, traj_idx: int) -> list[int]:
        n = len(self._trajectories[traj_idx]["xy"])
        nn = self._nn_indices[traj_idx]
        return [(nn + i) % n for i in range(self._W)]

    def _trajectory_blocked(self, traj_idx: int) -> bool:
        now_s = self.get_clock().now().nanoseconds * 1e-9
        max_age = float(self.get_parameter("trajectory_obstacle_max_age").value)
        if self._obstacle_xy.size == 0 or now_s - self._last_scan_time > max_age:
            return False

        radius = float(self.get_parameter("trajectory_block_radius").value)
        min_points = int(self.get_parameter("trajectory_obstacle_min_points").value)
        indices = self._window_indices(traj_idx)
        path_xy = self._trajectories[traj_idx]["xy"][indices]

        d2 = np.sum((self._obstacle_xy[:, None, :] - path_xy[None, :, :]) ** 2, axis=2)
        close_obstacles = np.any(d2 <= radius * radius, axis=1)
        return int(np.count_nonzero(close_obstacles)) >= min_points

    def _select_trajectory(self) -> tuple[int, list[bool]]:
        blocked = [self._trajectory_blocked(i) for i in range(len(self._trajectories))]
        if len(self._trajectories) == 1:
            self._selection_initialized = True
            return 0, blocked

        current = self._selected_traj_idx
        if not self._selection_initialized:
            free = [i for i, is_blocked in enumerate(blocked) if not is_blocked]
            candidates = free if free else list(range(len(self._trajectories)))
            self._selection_initialized = True
            return min(candidates, key=self._trajectory_forward_score), blocked

        if not blocked[current]:
            return current, blocked

        free = [i for i, is_blocked in enumerate(blocked) if not is_blocked]
        if not free:
            return current, blocked

        nearest_free = min(
            free,
            key=self._trajectory_forward_score)
        return nearest_free, blocked

    # ── Publish rolling window ────────────────────────────────────────────────

    def _publish_window(self):
        selected_idx, blocked = self._select_trajectory()
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if selected_idx != self._selected_traj_idx:
            previous = self._selected_traj_idx
            self._selected_traj_idx = selected_idx
            self.get_logger().info(
                f"Switching trajectory {previous} -> {selected_idx}: "
                f"{self._trajectories[selected_idx]['name']} is clear")
        elif now_s - self._last_switch_log > float(self.get_parameter("trajectory_switch_log_period").value):
            self._last_switch_log = now_s
            states = ", ".join(
                f"{i}:{'blocked' if b else 'clear'}"
                for i, b in enumerate(blocked))
            self.get_logger().info(
                f"Selected trajectory {self._selected_traj_idx} "
                f"({self._trajectories[self._selected_traj_idx]['name']}); {states}")

        traj = self._trajectories[self._selected_traj_idx]
        now = self.get_clock().now().to_msg()
        indices = self._window_indices(self._selected_traj_idx)

        path_msg              = Path()
        path_msg.header.stamp = now
        path_msg.header.frame_id = self._frame_id

        speed_data: list[float] = []
        for idx in indices:
            ps = traj["poses"][idx]
            ps.header.stamp = now
            path_msg.poses.append(ps)
            speed_data.append(float(traj["speeds"][idx]))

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
