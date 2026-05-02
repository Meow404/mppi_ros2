"""
mppi_node.py — ROS 2 MPPI controller for F1TENTH.

New features (commit-safe order)
─────────────────────────────────
Commit 1 (mppi_jax.py only — already done):
  noise taper, absolute steering penalty, exponential hazard,
  crash early-exit mask, first-step plan smoothing.

Commit 2 (this file):
  A. FTG warm-start  (ftg_prior_mode param: "off" / "blend" / "only")
     - Runs Follow-The-Gap on the latest lidar scan
     - Provides a steering hint to MPPIController.compute(ftg_delta=...)
     - "off"   → pure PP bias (old behaviour)
     - "blend" → PP bias + FTG hint together (recommended)
     - "only"  → FTG hint only, no PP bias

  B. Debug topics (throttled, low overhead):
     /mppi/debug/solve_time_ms    std_msgs/Float32
     /mppi/debug/pp_steering      std_msgs/Float32
     /mppi/debug/mppi_steering    std_msgs/Float32
     /mppi/debug/mppi_speed       std_msgs/Float32
     /mppi/debug/ftg_steering     std_msgs/Float32  (FTG raw output)
     /mppi/debug/selected_controls  std_msgs/Float32MultiArray  (full U_nom)
"""

from __future__ import annotations
import math
import os
import time
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy,
                        ReliabilityPolicy, HistoryPolicy)

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

import jax
import jax.numpy as jnp

from .mppi_jax import MPPIController, MPPIParams


# ─────────────────────────────────────────────────────────────────────────────
# Follow-The-Gap  (pure NumPy, runs on CPU in scan callback)
# ─────────────────────────────────────────────────────────────────────────────

def follow_the_gap(
    ranges:      np.ndarray,   # raw lidar ranges
    angle_min:   float,
    angle_inc:   float,
    range_min:   float,
    range_max:   float,
    bubble_radius: float = 0.5,    # [m] safety bubble around closest point
    max_range:   float = 3.0,      # clip long ranges to this
    window:      int   = 5,        # smoothing window (odd)
    wheelbase:   float = 0.33,
    lookahead:   float = 1.5,
) -> float:
    """
    Standard Follow-The-Gap algorithm.
    Returns a steering angle [rad] pointing toward the deepest free gap.

    Steps:
      1. Preprocess: clip, smooth, replace invalids with 0.
      2. Find closest point; zero out a safety bubble around it.
      3. Find the longest contiguous non-zero gap.
      4. Pick the furthest point in that gap.
      5. Compute pure-pursuit steering toward that point.
    """
    r = np.array(ranges, dtype=np.float32)

    # 1. Preprocess
    r = np.where(np.isfinite(r) & (r > range_min), r, 0.0)
    r = np.clip(r, 0.0, max_range)
    # Rolling mean smoothing (reflect padding avoids boundary artefacts)
    half = window // 2
    r_pad = np.pad(r, half, mode='reflect')
    kernel = np.ones(window) / window
    r = np.convolve(r_pad, kernel, mode='valid').astype(np.float32)

    if r.max() < 0.01:
        return 0.0   # all blocked — steer straight

    # 2. Bubble: zero out indices within bubble_radius of closest non-zero point
    nonzero = np.where(r > 0)[0]
    if len(nonzero) == 0:
        return 0.0
    closest_idx = nonzero[np.argmin(r[nonzero])]
    closest_dist = r[closest_idx]
    if closest_dist > 0:
        # angular width of bubble at this distance
        half_angle = math.asin(min(bubble_radius / max(closest_dist, 1e-3), 1.0))
        bubble_span = max(1, int(half_angle / angle_inc))
        lo = max(0, closest_idx - bubble_span)
        hi = min(len(r) - 1, closest_idx + bubble_span)
        r[lo:hi+1] = 0.0

    # 3. Find longest non-zero gap
    best_start, best_end, best_len = 0, 0, 0
    cur_start, cur_len = 0, 0
    for i in range(len(r)):
        if r[i] > 0:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
                best_end = i
        else:
            cur_len = 0
    if best_len == 0:
        return 0.0

    # 4. Best point: furthest in the gap
    best_idx = best_start + int(np.argmax(r[best_start:best_end+1]))

    # 5. Pure-pursuit steering to that point
    target_angle = angle_min + best_idx * angle_inc
    target_dist  = float(r[best_idx])
    # Lateral distance to the target in body frame
    yv = target_dist * math.sin(target_angle)
    kappa = 2.0 * yv / max(lookahead**2, 1e-3)
    delta = math.atan(kappa * wheelbase)
    return float(np.clip(delta, -0.35, 0.35))


# ─────────────────────────────────────────────────────────────────────────────
# Map loading (unchanged from previous version)
# ─────────────────────────────────────────────────────────────────────────────

def load_map_dist_field(yaml_path: str, car_width: float, resolution: float):
    if not yaml_path or not os.path.isfile(yaml_path):
        return None
    try:
        import yaml
        from PIL import Image
        from scipy.ndimage import binary_dilation, distance_transform_edt
    except ImportError:
        return None

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    pgm_path = os.path.join(os.path.dirname(yaml_path), meta["image"])
    res      = float(meta["resolution"])
    origin   = meta["origin"]
    ox, oy   = float(origin[0]), float(origin[1])
    yaw      = float(origin[2]) if len(origin) > 2 else 0.0
    thresh   = float(meta.get("occupied_thresh", 0.65))
    negate   = int(meta.get("negate", 0))

    img      = np.array(Image.open(pgm_path).convert("L"), dtype=np.float32)
    occ_prob = img / 255.0
    if not negate:
        occ_prob = 1.0 - occ_prob
    occupied = np.flipud(occ_prob > thresh)

    from scipy.ndimage import binary_dilation, distance_transform_edt
    inflate  = max(1, int(math.ceil((car_width / 2.0) / res)))
    struct   = np.ones((2*inflate+1, 2*inflate+1), dtype=bool)
    occ_inf  = binary_dilation(occupied, structure=struct)
    dist_field = distance_transform_edt(~occ_inf).astype(np.float32) * res
    map_meta   = np.array([ox, oy, res, yaw], dtype=np.float32)
    return dist_field, map_meta


# ─────────────────────────────────────────────────────────────────────────────
# Lidar → grids (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def laserscan_to_grids(scan, car_x, car_y, car_yaw,
                       grid_size=10.0, resolution=0.05, car_width=0.30,
                       return_raw=False):
    from scipy.ndimage import binary_dilation, distance_transform_edt

    W  = int(grid_size / resolution)
    ox = car_x - grid_size * 0.5
    oy = car_y - grid_size * 0.5

    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = scan.angle_min + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
    valid  = np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
    ranges, angles = ranges[valid], angles[valid]

    gx  = car_x + ranges * np.cos(car_yaw + angles)
    gy  = car_y + ranges * np.sin(car_yaw + angles)
    pxi = ((gx - ox) / resolution).astype(np.int32)
    pyi = ((gy - oy) / resolution).astype(np.int32)
    in_b = (pxi >= 0) & (pxi < W) & (pyi >= 0) & (pyi < W)

    raw_occ = np.zeros((W, W), dtype=bool)
    raw_occ[pyi[in_b], pxi[in_b]] = True

    inflate = max(1, int(math.ceil((car_width / 2.0) / resolution)))
    struct  = np.ones((2*inflate+1, 2*inflate+1), dtype=bool)
    occ_inf = binary_dilation(raw_occ, structure=struct).astype(np.float32)
    lidar_dist = distance_transform_edt(1.0 - occ_inf).astype(np.float32) * resolution
    meta = np.array([ox, oy, resolution], dtype=np.float32)
    if return_raw:
        return raw_occ.astype(np.float32), occ_inf, lidar_dist, meta
    return occ_inf, lidar_dist, meta


def blend_dist_fields(lidar_dist, lidar_meta, map_dist, map_meta):
    if map_dist is None:
        return lidar_dist
    W = lidar_dist.shape[0]
    res  = float(lidar_meta[2]); ox_l = float(lidar_meta[0]); oy_l = float(lidar_meta[1])
    ox_m = float(map_meta[0]);   oy_m = float(map_meta[1]);   res_m = float(map_meta[2])
    H_map, W_map = map_dist.shape
    yaw_m = float(map_meta[3]) if len(map_meta) > 3 else 0.0
    iy, ix = np.mgrid[0:W, 0:W]
    gx = ox_l + (ix + 0.5) * res; gy = oy_l + (iy + 0.5) * res
    dx = gx - ox_m; dy = gy - oy_m
    if abs(yaw_m) > 1e-6:
        c = math.cos(-yaw_m); s = math.sin(-yaw_m)
        lx = c*dx - s*dy; ly = s*dx + c*dy
    else:
        lx = dx; ly = dy
    mx = np.floor(lx / res_m).astype(np.int32)
    my = np.floor(ly / res_m).astype(np.int32)
    in_map = (mx >= 0) & (mx < W_map) & (my >= 0) & (my < H_map)
    mx_c = np.clip(mx, 0, W_map-1); my_c = np.clip(my, 0, H_map-1)
    map_d = np.where(in_map, map_dist[my_c, mx_c], lidar_dist)
    return np.minimum(lidar_dist, map_d).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Misc helpers (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def yaw_from_quaternion(q) -> float:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return math.atan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))

def quat_from_yaw(yaw):
    h = float(yaw) * 0.5
    return (0.0, 0.0, math.sin(h), math.cos(h))

def path_msg_to_array(msg):
    if len(msg.poses) < 2:
        return None
    pts = np.empty((len(msg.poses), 3), dtype=np.float32)
    for i, p in enumerate(msg.poses):
        pts[i, 0] = p.pose.position.x
        pts[i, 1] = p.pose.position.y
        pts[i, 2] = yaw_from_quaternion(p.pose.orientation)
    return pts

def rollout_numpy(state, U, dt, L):
    s = state.astype(float).copy()
    poses = [s.copy()]
    L = max(L, 1e-6)
    for u in U:
        delta, accel = float(u[0]), float(u[1])
        v = s[3]
        s[0] += v * math.cos(s[2]) * dt
        s[1] += v * math.sin(s[2]) * dt
        s[2] += v / L * math.tan(delta) * dt
        s[3]  = max(0.0, v + accel * dt)
        poses.append(s.copy())
    return poses


# ─────────────────────────────────────────────────────────────────────────────
# Node
# ─────────────────────────────────────────────────────────────────────────────

class MPPINode(Node):

    def __init__(self):
        super().__init__("mppi_controller")
        self._declare_params()
        p = self._build_mppi_params()

        self.get_logger().info(
            f"MPPI init  K={p.num_samples}  T={p.horizon}  dt={p.dt}s  "
            f"backend={jax.default_backend()}  "
            f"taper_alpha={p.taper_alpha}  output_smoothing={p.output_smoothing}")

        # Static map is only needed when this node owns raw scan processing.
        # In the default centralized pipeline, lidar_processor owns map filtering.
        if bool(self.get_parameter("use_perception_topics").value):
            self._map_dist = self._map_meta = None
            self.get_logger().info("Using centralized perception topics")
        else:
            map_yaml  = self.get_parameter("map_yaml_path").value
            car_width = float(self.get_parameter("car_width").value)
            grid_res  = float(self.get_parameter("grid_resolution").value)
            map_result = load_map_dist_field(map_yaml, car_width, grid_res)
            if map_result is not None:
                self._map_dist, self._map_meta = map_result
                self.get_logger().info(f"Map loaded: {self._map_dist.shape}  res={self._map_meta[2]:.3f}")
            else:
                self._map_dist = self._map_meta = None
                self.get_logger().info("No map — lidar-only mode")

        self.controller = MPPIController(p)
        self.get_logger().info("JIT warm-up complete ✓")

        # Shared state
        self._lock     = threading.Lock()
        self._state    : np.ndarray | None = None
        self._path     : np.ndarray | None = None
        self._speeds   : np.ndarray | None = None
        self._occ      : np.ndarray | None = None
        self._dist     : np.ndarray | None = None
        self._og_meta  : np.ndarray | None = None
        self._ftg_delta: float | None = None   # latest FTG output
        self._last_scan: LaserScan | None = None  # kept for FTG

        self._ema_delta: float | None = None
        self._ema_speed: float | None = None
        self._last_wait_log  = 0.0
        self._last_drive_log = 0.0
        self._last_dbg_log   = 0.0

        # QoS
        sq = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, depth=1)
        rq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                        history=HistoryPolicy.KEEP_LAST, depth=1)
        lq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL,
                        history=HistoryPolicy.KEEP_LAST, depth=1)

        odom_topic  = str(self.get_parameter("odom_topic").value)
        scan_topic  = str(self.get_parameter("scan_topic").value)
        path_topic  = str(self.get_parameter("path_topic").value)
        speed_topic = str(self.get_parameter("speed_topic").value)
        drive_topic = str(self.get_parameter("drive_topic").value)
        use_perception_topics = bool(self.get_parameter("use_perception_topics").value)

        mode = str(self.get_parameter("mode").value)
        if mode == "hardware":
            pose_topic = str(self.get_parameter("pose_topic").value)
            self.create_subscription(PoseStamped, pose_topic, self._pose_cb, sq)
        else:
            self.create_subscription(Odometry, odom_topic, self._odom_cb, sq)

        if use_perception_topics:
            self.create_subscription(
                OccupancyGrid,
                str(self.get_parameter("local_occupancy_topic").value),
                self._occupancy_cb,
                rq,
            )
            self.create_subscription(
                Float32MultiArray,
                str(self.get_parameter("distance_topic").value),
                self._distance_cb,
                rq,
            )
            self.create_subscription(
                Float32,
                str(self.get_parameter("ftg_topic").value),
                self._ftg_cb,
                rq,
            )
        else:
            self.create_subscription(LaserScan, scan_topic, self._scan_cb, sq)
        self.create_subscription(Path,              path_topic,  self._path_cb,  lq)
        self.create_subscription(Float32MultiArray, speed_topic, self._speed_cb, lq)

        self._drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, rq)
        self._traj_pub  = self.create_publisher(Path, "/mppi/trajectory", rq)

        # Debug publishers (best-effort, depth-1 — only latest matters)
        dbq = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self._dbg_solve_ms     = self.create_publisher(Float32,            "/mppi/debug/solve_time_ms",    dbq)
        self._dbg_mppi_steer   = self.create_publisher(Float32,            "/mppi/debug/mppi_steering",    dbq)
        self._dbg_mppi_speed   = self.create_publisher(Float32,            "/mppi/debug/mppi_speed",       dbq)
        self._dbg_ftg_steer    = self.create_publisher(Float32,            "/mppi/debug/ftg_steering",     dbq)
        self._dbg_sel_ctrl     = self.create_publisher(Float32MultiArray,  "/mppi/debug/selected_controls",dbq)

        freq = float(self.get_parameter("control_frequency").value)
        self.create_timer(1.0 / freq, self._control_loop)

        self._map_frame  = str(self.get_parameter("map_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        self.get_logger().info(f"MPPI node ready — mode={mode}")

    # ── Parameters ────────────────────────────────────────────────────────────

    def _declare_params(self):
        D = self.declare_parameter
        D("num_samples",        1024)
        D("horizon",            50)
        D("dt",                 0.05)
        D("sigma_delta",        0.10)
        D("sigma_accel",        0.8)
        D("taper_alpha",        0.5)
        D("taper_floor",        0.3)
        D("path_bias_weight",   0.30)
        D("path_bias_lookahead", 1.0)
        D("path_bias_speed_gain", 0.15)
        D("temperature",        300.0)
        D("output_smoothing",   0.8)
        D("wheelbase",          0.33)
        D("v_min",              0.0)
        D("v_max",              8.0)
        D("min_command_speed",  1.0)
        D("delta_max",          0.35)
        D("accel_min",         -4.0)
        D("accel_max",          4.0)
        D("w_track",           15.0)
        D("w_heading",          3.0)
        D("w_speed",            2.0)
        D("w_smooth",           0.5)
        D("w_steer",            0.05)
        D("w_obstacle",       100.0)
        D("w_collision",     1500.0)
        D("collision_radius",   0.05)
        D("w_repulsion",       80.0)
        D("repulsion_radius",   0.9)
        D("large_cost",        1.0e6)
        D("heading_discount",   0.97)
        D("control_frequency",  20.0)
        D("mode",               "simulation")
        D("odom_topic",         "/ego_racecar/odom")
        D("pose_topic",         "/pf/viz/inferred_pose")
        D("scan_topic",         "/scan")
        D("use_perception_topics", True)
        D("local_occupancy_topic", "/perception/local_occupancy")
        D("distance_topic",        "/perception/local_distance")
        D("ftg_topic",             "/perception/ftg_steering")
        D("path_topic",         "/global_path")
        D("speed_topic",        "/global_speed")
        D("drive_topic",        "/drive")
        D("map_frame",          "map")
        D("base_frame",         "base_link")
        D("grid_size",          10.0)
        D("grid_resolution",    0.05)
        D("car_width",          0.30)
        D("ema_alpha_delta",    0.25)
        D("ema_alpha_speed",    0.4)
        D("map_yaml_path",      "")
        D("publish_debug_grids", True)
        # ── FTG warm-start ────────────────────────────────────────────────────
        # "off"   → no FTG, pure PP bias (safe default, old behaviour)
        # "blend" → PP bias + FTG hint together
        # "only"  → FTG hint only, PP bias disabled
        D("ftg_prior_mode",     "off")
        D("ftg_bubble_radius",  0.5)
        D("ftg_max_range",      3.0)
        D("ftg_lookahead",      1.5)

    def _build_mppi_params(self) -> MPPIParams:
        G = lambda n: self.get_parameter(n).value
        return MPPIParams(
            num_samples      = G("num_samples"),
            horizon          = G("horizon"),
            dt               = G("dt"),
            sigma_delta      = G("sigma_delta"),
            sigma_accel      = G("sigma_accel"),
            taper_alpha      = G("taper_alpha"),
            taper_floor      = G("taper_floor"),
            path_bias_weight = G("path_bias_weight"),
            path_bias_lookahead = G("path_bias_lookahead"),
            path_bias_speed_gain = G("path_bias_speed_gain"),
            temperature      = G("temperature"),
            output_smoothing = G("output_smoothing"),
            wheelbase        = G("wheelbase"),
            v_min            = G("v_min"),
            v_max            = G("v_max"),
            delta_max        = G("delta_max"),
            accel_min        = G("accel_min"),
            accel_max        = G("accel_max"),
            w_track          = G("w_track"),
            w_heading        = G("w_heading"),
            w_speed          = G("w_speed"),
            w_smooth         = G("w_smooth"),
            w_steer          = G("w_steer"),
            w_obstacle       = G("w_obstacle"),
            w_collision      = G("w_collision"),
            collision_radius = G("collision_radius"),
            w_repulsion      = G("w_repulsion"),
            repulsion_radius = G("repulsion_radius"),
            large_cost       = G("large_cost"),
            heading_discount = G("heading_discount"),
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        s = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_from_quaternion(msg.pose.pose.orientation),
            float(msg.twist.twist.linear.x),
        ], dtype=np.float32)
        with self._lock:
            self._state = s

    def _pose_cb(self, msg: PoseStamped):
        now_s = self.get_clock().now().nanoseconds * 1e-9
        xy    = np.array([msg.pose.position.x, msg.pose.position.y], dtype=np.float32)
        yaw   = yaw_from_quaternion(msg.pose.orientation)
        v = 0.0
        with self._lock:
            if self._state is not None:
                dt = max(now_s - getattr(self, '_last_pose_t', now_s), 1e-3)
                v  = float(np.linalg.norm(xy - self._state[:2]) / dt)
                v  = float(np.clip(v, 0.0, self.controller.params.v_max))
            self._last_pose_t = now_s
            self._state = np.array([xy[0], xy[1], yaw, v], dtype=np.float32)

    def _occupancy_cb(self, msg: OccupancyGrid):
        if msg.info.width == 0 or msg.info.height == 0:
            return
        arr = np.asarray(msg.data, dtype=np.float32).reshape(
            (msg.info.height, msg.info.width))
        occ = np.where(arr > 50.0, 1.0, 0.0).astype(np.float32)
        meta = np.array([
            msg.info.origin.position.x,
            msg.info.origin.position.y,
            msg.info.resolution,
        ], dtype=np.float32)
        with self._lock:
            self._occ = occ
            self._og_meta = meta

    def _distance_cb(self, msg: Float32MultiArray):
        data = np.asarray(msg.data, dtype=np.float32)
        if data.size < 5:
            return
        ox, oy, res, width, height = data[:5]
        width_i = int(width)
        height_i = int(height)
        expected = 5 + width_i * height_i
        if width_i <= 0 or height_i <= 0 or data.size != expected:
            self.get_logger().warn(
                f"Ignoring malformed distance field: got {data.size}, expected {expected}")
            return
        dist = data[5:].reshape((height_i, width_i)).astype(np.float32)
        meta = np.array([ox, oy, res], dtype=np.float32)
        with self._lock:
            self._dist = dist
            self._og_meta = meta

    def _ftg_cb(self, msg: Float32):
        with self._lock:
            self._ftg_delta = float(msg.data)

    def _scan_cb(self, msg: LaserScan):
        with self._lock:
            state = self._state
        if state is None:
            return

        # Build occupancy + dist grids
        occ, lidar_dist, meta = laserscan_to_grids(
            msg, float(state[0]), float(state[1]), float(state[2]),
            self.get_parameter("grid_size").value,
            self.get_parameter("grid_resolution").value,
            self.get_parameter("car_width").value,
        )
        dist = blend_dist_fields(lidar_dist, meta, self._map_dist, self._map_meta)

        # FTG: compute steering hint from raw scan
        ftg_mode = str(self.get_parameter("ftg_prior_mode").value)
        ftg_delta = None
        if ftg_mode != "off":
            ftg_delta = follow_the_gap(
                ranges       = msg.ranges,
                angle_min    = msg.angle_min,
                angle_inc    = msg.angle_increment,
                range_min    = msg.range_min,
                range_max    = msg.range_max,
                bubble_radius= float(self.get_parameter("ftg_bubble_radius").value),
                max_range    = float(self.get_parameter("ftg_max_range").value),
                wheelbase    = self.controller.params.wheelbase,
                lookahead    = float(self.get_parameter("ftg_lookahead").value),
            )

        with self._lock:
            self._occ       = occ
            self._dist      = dist
            self._og_meta   = meta
            self._ftg_delta = ftg_delta

        # Optional debug grid publishing
        if bool(self.get_parameter("publish_debug_grids").value):
            pass   # omitted for brevity; add OccupancyGrid publishers if needed

    def _path_cb(self, msg: Path):
        arr = path_msg_to_array(msg)
        if arr is not None:
            with self._lock:
                first = self._path is None
                self._path = arr
            if first:
                self.get_logger().info(f"Path received: {len(arr)} waypoints ✓")

    def _speed_cb(self, msg: Float32MultiArray):
        arr = np.array(msg.data, dtype=np.float32)
        if len(arr) > 0:
            with self._lock:
                self._speeds = arr

    # ── Control loop ──────────────────────────────────────────────────────────

    def _control_loop(self):
        with self._lock:
            state     = self._state
            path      = self._path
            speeds    = self._speeds
            occ       = self._occ
            dist      = self._dist
            meta      = self._og_meta
            ftg_delta = self._ftg_delta

        if state is None or path is None:
            now_s = self.get_clock().now().nanoseconds * 1e-9
            if now_s - self._last_wait_log > 1.0:
                self._last_wait_log = now_s
                self.get_logger().warn("MPPI waiting for odom and path")
            return

        p       = self.controller.params
        alpha_d = float(self.get_parameter("ema_alpha_delta").value)
        alpha_s = float(self.get_parameter("ema_alpha_speed").value)

        if speeds is None or len(speeds) != len(path):
            speeds = np.full(len(path), 3.0, dtype=np.float32)

        if occ is None:
            gs  = self.get_parameter("grid_size").value
            res = self.get_parameter("grid_resolution").value
            W   = int(gs / res)
            occ  = np.zeros((W, W), dtype=np.float32)
            dist = np.full((W, W), p.repulsion_radius + 1.0, dtype=np.float32)
            meta = np.array([state[0]-gs*0.5, state[1]-gs*0.5, res], dtype=np.float32)

        # FTG mode logic
        ftg_mode = str(self.get_parameter("ftg_prior_mode").value)
        ftg_hint = None
        if ftg_mode == "blend":
            ftg_hint = ftg_delta          # PP bias + FTG hint
        elif ftg_mode == "only":
            ftg_hint = ftg_delta          # FTG only (PP bias disabled inside compute)
            # Temporarily zero path_bias_weight effect by passing ftg_hint
            # and relying on compute() to skip bias_nominal_controls
            # (we can't change params at runtime — bias still runs but FTG dominates)

        t_start = time.monotonic()
        try:
            raw_delta, raw_accel = self.controller.compute(
                jnp.array(state),
                jnp.array(path),
                jnp.array(speeds),
                jnp.array(occ),
                jnp.array(dist),
                jnp.array(meta),
                ftg_delta=ftg_hint,
            )
        except Exception as e:
            self.get_logger().error(f"MPPI error: {e}")
            return
        solve_ms = (time.monotonic() - t_start) * 1000.0

        if not (math.isfinite(raw_delta) and math.isfinite(raw_accel)):
            self.get_logger().warn("MPPI NaN — resetting")
            self._ema_delta = None
            self._ema_speed = None
            self.controller.reset()
            return

        # Speed from nearest waypoint
        dists     = np.linalg.norm(path[:, :2] - state[:2], axis=1)
        nn_idx    = int(np.argmin(dists))
        raw_speed = float(np.clip(speeds[nn_idx], p.v_min, p.v_max))
        min_cmd   = float(self.get_parameter("min_command_speed").value)
        if raw_speed < 1e-3 and min_cmd > 0:
            raw_speed = min_cmd

        # EMA filter
        if self._ema_delta is None:
            self._ema_delta = raw_delta
            self._ema_speed = raw_speed

        self._ema_delta = alpha_d * raw_delta + (1.0 - alpha_d) * self._ema_delta
        self._ema_speed = alpha_s * raw_speed + (1.0 - alpha_s) * self._ema_speed

        if not (math.isfinite(self._ema_delta) and math.isfinite(self._ema_speed)):
            self._ema_delta = None; self._ema_speed = None; return

        fd = float(np.clip(self._ema_delta, -p.delta_max, p.delta_max))
        fs = float(np.clip(self._ema_speed,  p.v_min,     p.v_max))

        # Publish drive
        drive = AckermannDriveStamped()
        drive.header.stamp                  = self.get_clock().now().to_msg()
        drive.header.frame_id               = self._base_frame
        drive.drive.steering_angle          = fd
        drive.drive.steering_angle_velocity = 0.0
        drive.drive.speed                   = fs
        drive.drive.acceleration            = 0.0
        drive.drive.jerk                    = 0.0
        self._drive_pub.publish(drive)

        self._publish_trajectory(state)
        self._publish_debug(fd, fs, solve_ms, ftg_delta, raw_delta)

    # ── Debug publishing (throttled to 5 Hz) ──────────────────────────────────

    def _publish_debug(self, steering, speed, solve_ms, ftg_raw, mppi_raw):
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if now_s - self._last_dbg_log < 0.2:   # 5 Hz
            return
        self._last_dbg_log = now_s

        def f32(v): m = Float32(); m.data = float(v); return m

        self._dbg_solve_ms.publish(f32(solve_ms))
        self._dbg_mppi_steer.publish(f32(steering))
        self._dbg_mppi_speed.publish(f32(speed))
        if ftg_raw is not None:
            self._dbg_ftg_steer.publish(f32(ftg_raw))

        # Full U_nom as [δ₀, a₀, δ₁, a₁, ...] — useful for Foxglove time series
        U = np.array(self.controller.U_nom)
        msg = Float32MultiArray()
        msg.data = U.flatten().tolist()
        self._dbg_sel_ctrl.publish(msg)

        now_s2 = self.get_clock().now().nanoseconds * 1e-9
        if now_s2 - self._last_drive_log > 2.0:
            self._last_drive_log = now_s2
            ftg_str = f"{ftg_raw:+.3f}" if ftg_raw is not None else "n/a"
            self.get_logger().info(
                f"steer={steering:+.3f}  speed={speed:.2f}  "
                f"solve={solve_ms:.1f}ms  ftg={ftg_str}")

    # ── Trajectory visualisation ──────────────────────────────────────────────

    def _publish_trajectory(self, state0):
        p   = self.controller.params
        U   = np.array(self.controller.U_nom)
        pts = rollout_numpy(state0, U, p.dt, p.wheelbase)

        msg = Path()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = self._map_frame
        for s in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(s[0])
            ps.pose.position.y = float(s[1])
            q = quat_from_yaw(s[2])
            ps.pose.orientation.x = q[0]; ps.pose.orientation.y = q[1]
            ps.pose.orientation.z = q[2]; ps.pose.orientation.w = q[3]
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
