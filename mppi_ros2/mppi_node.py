"""
mppi_node.py — ROS 2 MPPI controller for F1TENTH.

Subscriptions
─────────────
/scan              sensor_msgs/LaserScan
/ego_racecar/odom  nav_msgs/Odometry
/global_path       nav_msgs/Path
/global_speed      std_msgs/Float32MultiArray   (per-waypoint speed targets)

Publications
────────────
/drive             ackermann_msgs/AckermannDriveStamped
/mppi/trajectory   nav_msgs/Path   (nominal rollout for RViz)

Features
────────
- Speed profile remapped by global_path_publisher via speed_min/speed_max
- EMA filter on output steering angle and speed command
"""

from __future__ import annotations
import math
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy,
                        ReliabilityPolicy, HistoryPolicy)

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray

import jax
import jax.numpy as jnp

from .mppi_jax import MPPIController, MPPIParams


# ─────────────────────────────────────────────────────────────────────────────
# Quaternion helpers
# ─────────────────────────────────────────────────────────────────────────────

def yaw_from_quaternion(q) -> float:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: float):
    h = float(yaw) * 0.5
    return (0.0, 0.0, math.sin(h), math.cos(h))


# ─────────────────────────────────────────────────────────────────────────────
# Lidar → occupancy grid (vectorised, no Python loop)
# ─────────────────────────────────────────────────────────────────────────────

def laserscan_to_occupancy(
    scan: LaserScan,
    car_x: float, car_y: float, car_yaw: float,
    grid_size: float = 10.0,
    resolution: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    W  = int(grid_size / resolution)
    ox = car_x - grid_size * 0.5
    oy = car_y - grid_size * 0.5

    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = (scan.angle_min
              + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment)

    valid  = np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
    ranges = ranges[valid]
    angles = angles[valid]

    gx = car_x + ranges * np.cos(car_yaw + angles)
    gy = car_y + ranges * np.sin(car_yaw + angles)

    pxi = ((gx - ox) / resolution).astype(np.int32)
    pyi = ((gy - oy) / resolution).astype(np.int32)

    in_b = (pxi >= 0) & (pxi < W) & (pyi >= 0) & (pyi < W)
    occ  = np.zeros((W, W), dtype=np.float32)
    occ[pyi[in_b], pxi[in_b]] = 1.0

    return occ, np.array([ox, oy, resolution], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Path message → numpy
# ─────────────────────────────────────────────────────────────────────────────

def path_msg_to_array(msg: Path) -> np.ndarray | None:
    if len(msg.poses) < 2:
        return None
    pts = np.empty((len(msg.poses), 3), dtype=np.float32)
    for i, p in enumerate(msg.poses):
        pts[i, 0] = p.pose.position.x
        pts[i, 1] = p.pose.position.y
        pts[i, 2] = yaw_from_quaternion(p.pose.orientation)
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# Numpy rollout for visualisation only
# ─────────────────────────────────────────────────────────────────────────────

def rollout_numpy(state: np.ndarray, U: np.ndarray, dt: float, L: float):
    s = state.astype(float).copy()
    poses = [s.copy()]
    L = max(L, 1e-6)
    for u in U:
        delta, accel = float(u[0]), float(u[1])
        s[0] += s[3] * math.cos(s[2]) * dt
        s[1] += s[3] * math.sin(s[2]) * dt
        s[2] += s[3] / L * math.tan(delta) * dt
        s[3] += accel * dt
        poses.append(s.copy())
    return poses


# ─────────────────────────────────────────────────────────────────────────────
# ROS 2 Node
# ─────────────────────────────────────────────────────────────────────────────

class MPPINode(Node):

    def __init__(self):
        super().__init__("mppi_controller")

        self._declare_params()
        p = self._build_mppi_params()

        self.get_logger().info(
            f"MPPI init  K={p.num_samples}  T={p.horizon}  dt={p.dt}s  "
            f"backend={jax.default_backend()}"
        )
        self.controller = MPPIController(p)
        self.get_logger().info("JIT warm-up complete ✓")

        self._lock    = threading.Lock()
        self._state   : np.ndarray | None = None   # (4,)
        self._path    : np.ndarray | None = None   # (N, 3)
        self._speeds  : np.ndarray | None = None   # (N,) raw from publisher
        self._occ     : np.ndarray | None = None   # (H, W)
        self._og_meta : np.ndarray | None = None   # (3,)

        # EMA filter state — initialised on first command
        self._ema_delta : float | None = None   # filtered steering [rad]
        self._ema_speed : float | None = None   # filtered speed    [m/s]

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST, depth=1)

        self.create_subscription(Odometry,          "/ego_racecar/odom", self._odom_cb,  sensor_qos)
        self.create_subscription(LaserScan,         "/scan",             self._scan_cb,  sensor_qos)
        self.create_subscription(Path,              "/global_path",      self._path_cb,  latched_qos)
        self.create_subscription(Float32MultiArray, "/global_speed",     self._speed_cb, latched_qos)

        self._drive_pub = self.create_publisher(AckermannDriveStamped, "/drive",           reliable_qos)
        self._traj_pub  = self.create_publisher(Path,                  "/mppi/trajectory", reliable_qos)

        freq = float(self.get_parameter("control_frequency").value)
        self.create_timer(1.0 / freq, self._control_loop)

        self.get_logger().info(
            f"MPPI node ready  "
            f"ema_alpha_delta={self.get_parameter('ema_alpha_delta').value:.2f}  "
            f"ema_alpha_speed={self.get_parameter('ema_alpha_speed').value:.2f}"
        )

    # ── Parameter helpers ────────────────────────────────────────────────────

    def _declare_params(self):
        D = self.declare_parameter
        D("num_samples",        1024)
        D("horizon",            50)
        D("dt",                 0.05)
        D("sigma_delta",        0.10)
        D("sigma_accel",        0.8)
        D("temperature",        0.05)
        D("wheelbase",          0.33)
        D("v_min",              0.0)
        D("v_max",              8.0)
        D("delta_max",          0.35)
        D("accel_min",         -4.0)
        D("accel_max",          4.0)
        D("w_track",           15.0)
        D("w_heading",          3.0)
        D("w_speed",            2.0)
        D("w_smooth",           0.5)
        D("w_obstacle",       100.0)
        D("control_frequency",  20.0)
        D("grid_size",          10.0)
        D("grid_resolution",    0.05)
        # EMA smoothing factors: α close to 1 = fast/raw, close to 0 = heavy smooth
        D("ema_alpha_delta",    0.4)   # steering angle filter
        D("ema_alpha_speed",    0.6)   # speed command filter

    def _build_mppi_params(self) -> MPPIParams:
        G = lambda n: self.get_parameter(n).value
        return MPPIParams(
            num_samples  = G("num_samples"),
            horizon      = G("horizon"),
            dt           = G("dt"),
            sigma_delta  = G("sigma_delta"),
            sigma_accel  = G("sigma_accel"),
            temperature  = G("temperature"),
            wheelbase    = G("wheelbase"),
            v_min        = G("v_min"),
            v_max        = G("v_max"),
            delta_max    = G("delta_max"),
            accel_min    = G("accel_min"),
            accel_max    = G("accel_max"),
            w_track      = G("w_track"),
            w_heading    = G("w_heading"),
            w_speed      = G("w_speed"),
            w_smooth     = G("w_smooth"),
            w_obstacle   = G("w_obstacle"),
        )

    # ── Callbacks ────────────────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        s = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_from_quaternion(msg.pose.pose.orientation),
            math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y),
        ], dtype=np.float32)
        with self._lock:
            self._state = s

    def _scan_cb(self, msg: LaserScan):
        with self._lock:
            state = self._state
        if state is None:
            return
        occ, meta = laserscan_to_occupancy(
            msg, float(state[0]), float(state[1]), float(state[2]),
            self.get_parameter("grid_size").value,
            self.get_parameter("grid_resolution").value,
        )
        with self._lock:
            self._occ     = occ
            self._og_meta = meta

    def _path_cb(self, msg: Path):
        arr = path_msg_to_array(msg)
        if arr is not None:
            with self._lock:
                self._path = arr
            self.get_logger().info(f"Path received: {len(arr)} waypoints")

    def _speed_cb(self, msg: Float32MultiArray):
        arr = np.array(msg.data, dtype=np.float32)
        if len(arr) > 0:
            with self._lock:
                self._speeds = arr

    # ── Control loop ─────────────────────────────────────────────────────────

    def _control_loop(self):
        with self._lock:
            state  = self._state
            path   = self._path
            speeds = self._speeds
            occ    = self._occ
            meta   = self._og_meta

        if state is None or path is None:
            return

        p       = self.controller.params
        alpha_d = float(self.get_parameter("ema_alpha_delta").value)
        alpha_s = float(self.get_parameter("ema_alpha_speed").value)

        # speeds already remapped by global_path_publisher
        if speeds is None or len(speeds) != len(path):
            speeds = np.full(len(path), 3.0, dtype=np.float32)

        # Default occupancy grid
        if occ is None:
            gs  = self.get_parameter("grid_size").value
            res = self.get_parameter("grid_resolution").value
            W   = int(gs / res)
            occ  = np.zeros((W, W), dtype=np.float32)
            meta = np.array([state[0] - gs*0.5, state[1] - gs*0.5, res], dtype=np.float32)

        # MPPI compute
        try:
            raw_delta, accel_mss = self.controller.compute(
                jnp.array(state),
                jnp.array(path),
                jnp.array(speeds),
                jnp.array(occ),
                jnp.array(meta),
            )
        except Exception as e:
            self.get_logger().error(f"MPPI error: {e}")
            return

        # Raw speed command: integrate acceleration one step
        raw_speed = float(np.clip(state[3] + accel_mss * p.dt, p.v_min, p.v_max))

        # ── EMA filter ────────────────────────────────────────────────────────
        # y[t] = α·x[t] + (1-α)·y[t-1]
        # α=1 → no filtering (pass-through)
        # α→0 → heavy smoothing / slow response
        if self._ema_delta is None:
            # First call: seed with raw values so there's no startup transient
            self._ema_delta = raw_delta
            self._ema_speed = raw_speed

        self._ema_delta = alpha_d * raw_delta + (1.0 - alpha_d) * self._ema_delta
        self._ema_speed = alpha_s * raw_speed + (1.0 - alpha_s) * self._ema_speed

        # Clip filtered steering to hardware limit
        filtered_delta = float(np.clip(self._ema_delta, -p.delta_max, p.delta_max))
        filtered_speed = float(np.clip(self._ema_speed, p.v_min, p.v_max))

        # Publish
        drive = AckermannDriveStamped()
        drive.header.stamp              = self.get_clock().now().to_msg()
        drive.header.frame_id           = "base_link"
        drive.drive.steering_angle      = filtered_delta
        drive.drive.steering_angle_velocity = 0.0
        drive.drive.speed               = filtered_speed
        drive.drive.acceleration        = float(accel_mss)
        self._drive_pub.publish(drive)

        self._publish_trajectory(state)

    # ── Trajectory visualisation ─────────────────────────────────────────────

    def _publish_trajectory(self, state0: np.ndarray):
        p   = self.controller.params
        U   = np.array(self.controller.U_nom)
        pts = rollout_numpy(state0, U, p.dt, p.wheelbase)

        msg             = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        for s in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(s[0])
            ps.pose.position.y = float(s[1])
            q = quat_from_yaw(s[2])
            ps.pose.orientation.x = q[0]
            ps.pose.orientation.y = q[1]
            ps.pose.orientation.z = q[2]
            ps.pose.orientation.w = q[3]
            msg.poses.append(ps)
        self._traj_pub.publish(msg)


# ─────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = MPPINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
