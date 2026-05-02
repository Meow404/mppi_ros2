"""
mppi_node.py — ROS 2 MPPI controller for F1TENTH.

Subscriptions
─────────────
/scan              sensor_msgs/LaserScan
/ego_racecar/odom  nav_msgs/Odometry
/global_path       nav_msgs/Path
/global_speed      std_msgs/Float32MultiArray

Publications
────────────
/drive             ackermann_msgs/AckermannDriveStamped
/mppi/trajectory   nav_msgs/Path

Map support
───────────
Set map_yaml_path in params to load a ROS PGM/YAML map at startup.
The map distance field is blended with the lidar distance field so MPPI
sees static walls long before the lidar can detect them.
Set map_yaml_path: "" to run lidar-only (original behaviour).
"""

from __future__ import annotations
import math
import os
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
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

import jax
import jax.numpy as jnp

from .mppi_jax import MPPIController, MPPIParams


# ─────────────────────────────────────────────────────────────────────────────
# Map loading
# ─────────────────────────────────────────────────────────────────────────────

def load_map_dist_field(yaml_path: str, car_width: float, resolution: float
                        ) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load a ROS map (PGM + YAML) and return a global distance field.

    Returns (dist_field, map_meta) where:
        dist_field : (H, W) float32  metres to nearest occupied cell
        map_meta   : (4,)   [origin_x, origin_y, resolution, origin_yaw]
    Returns None if yaml_path is empty or not found.
    """
    if not yaml_path:
        return None
    if not os.path.isfile(yaml_path):
        return None

    try:
        import yaml
        from PIL import Image
        from scipy.ndimage import binary_dilation, distance_transform_edt
    except ImportError as e:
        return None   # optional deps missing — fall back to lidar only

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)

    pgm_path = os.path.join(os.path.dirname(yaml_path), meta["image"])
    res      = float(meta["resolution"])
    origin   = meta["origin"]
    ox, oy   = float(origin[0]), float(origin[1])
    yaw      = float(origin[2]) if len(origin) > 2 else 0.0
    thresh   = float(meta.get("occupied_thresh", 0.65))
    negate   = int(meta.get("negate", 0))

    from PIL import Image
    img      = np.array(Image.open(pgm_path).convert("L"), dtype=np.float32)
    occ_prob = img / 255.0
    if not negate:
        occ_prob = 1.0 - occ_prob
    occupied = (occ_prob > thresh).astype(bool)
    occupied = np.flipud(occupied)   # ROS: row 0 = top, y=0 = bottom

    from scipy.ndimage import binary_dilation, distance_transform_edt
    inflate = max(1, int(math.ceil((car_width / 2.0) / res)))
    struct  = np.ones((2*inflate+1, 2*inflate+1), dtype=bool)
    occ_inf = binary_dilation(occupied, structure=struct)

    dist_field = distance_transform_edt(~occ_inf).astype(np.float32) * res
    map_meta   = np.array([ox, oy, res, yaw], dtype=np.float32)
    return dist_field, map_meta


def add_random_obstacles_to_map(
    map_dist: np.ndarray,
    map_meta: np.ndarray,
    count: int,
    radius: float,
    min_wall_clearance: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Add synthetic circular obstacles into a global distance field.

    Returns (new_dist, obstacles), where obstacles is (N, 3) containing
    [world_x, world_y, radius] for RViz/debugging.
    """
    count = max(0, int(count))
    radius = max(0.0, float(radius))
    if count == 0 or radius <= 0.0:
        return map_dist, np.empty((0, 3), dtype=np.float32)

    H, W = map_dist.shape
    res = float(map_meta[2])
    ox = float(map_meta[0])
    oy = float(map_meta[1])
    yaw = float(map_meta[3]) if len(map_meta) > 3 else 0.0

    free = map_dist > (float(min_wall_clearance) + radius)
    ys, xs = np.nonzero(free)
    if len(xs) == 0:
        return map_dist, np.empty((0, 3), dtype=np.float32)

    rng = np.random.default_rng(int(seed))
    n = min(count, len(xs))
    chosen = rng.choice(len(xs), size=n, replace=False)
    xs = xs[chosen]
    ys = ys[chosen]

    grid_y, grid_x = np.mgrid[0:H, 0:W]
    lx_grid = (grid_x + 0.5) * res
    ly_grid = (grid_y + 0.5) * res

    c = math.cos(yaw)
    s = math.sin(yaw)
    out = map_dist.copy()
    obstacles = np.empty((n, 3), dtype=np.float32)
    for i, (cx_idx, cy_idx) in enumerate(zip(xs, ys)):
        cx_l = (float(cx_idx) + 0.5) * res
        cy_l = (float(cy_idx) + 0.5) * res
        circle_dist = np.sqrt((lx_grid - cx_l)**2 + (ly_grid - cy_l)**2) - radius
        out = np.minimum(out, np.maximum(circle_dist, 0.0).astype(np.float32))

        wx = ox + c * cx_l - s * cy_l
        wy = oy + s * cx_l + c * cy_l
        obstacles[i] = [wx, wy, radius]

    return out.astype(np.float32), obstacles


# ─────────────────────────────────────────────────────────────────────────────
# Lidar → occupancy + local distance field
# ─────────────────────────────────────────────────────────────────────────────

def laserscan_to_grids(
    scan: LaserScan,
    car_x: float, car_y: float, car_yaw: float,
    grid_size: float = 10.0,
    resolution: float = 0.05,
    car_width: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (occ, lidar_dist, og_meta).
    occ        : (W, W) float32 binary occupancy (inflated)
    lidar_dist : (W, W) float32 distance to nearest obstacle [m]
    og_meta    : (3,)   [ox, oy, resolution]
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt

    W  = int(grid_size / resolution)
    ox = car_x - grid_size * 0.5
    oy = car_y - grid_size * 0.5

    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = (scan.angle_min
              + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment)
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
    return occ_inf, lidar_dist, meta


def blend_dist_fields(
    lidar_dist: np.ndarray,  # (W, W)  local grid
    lidar_meta: np.ndarray,  # (3,)    [ox, oy, res]
    map_dist:   np.ndarray | None,  # (H_map, W_map) global
    map_meta:   np.ndarray | None,  # (4,)    [ox, oy, res, yaw]
) -> np.ndarray:
    """
    For each cell in the local lidar grid look up the map distance and
    take the conservative minimum (whichever source sees closer obstacle wins).
    If no map is loaded, returns lidar_dist unchanged.
    """
    if map_dist is None:
        return lidar_dist

    W    = lidar_dist.shape[0]
    res  = float(lidar_meta[2])
    ox_l = float(lidar_meta[0]); oy_l = float(lidar_meta[1])
    ox_m = float(map_meta[0]);   oy_m = float(map_meta[1])
    res_m = float(map_meta[2])
    H_map, W_map = map_dist.shape

    yaw_m = float(map_meta[3]) if len(map_meta) > 3 else 0.0

    iy, ix = np.mgrid[0:W, 0:W]
    gx = ox_l + (ix + 0.5) * res
    gy = oy_l + (iy + 0.5) * res

    # Convert world/map-frame cell centers into the ROS map image frame.
    # Odom is already expressed in the map frame, whose YAML origin is the
    # world pose of map cell (0, 0). Use floor so each point lands in the cell
    # that contains it; round would shift lookups by up to half a cell.
    dx = gx - ox_m
    dy = gy - oy_m
    if abs(yaw_m) > 1e-6:
        c = math.cos(-yaw_m)
        s = math.sin(-yaw_m)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
    else:
        lx = dx
        ly = dy
    mx = np.floor(lx / res_m).astype(np.int32)
    my = np.floor(ly / res_m).astype(np.int32)

    in_map = (mx >= 0) & (mx < W_map) & (my >= 0) & (my < H_map)
    mx_c   = np.clip(mx, 0, W_map - 1)
    my_c   = np.clip(my, 0, H_map - 1)
    map_d  = np.where(in_map, map_dist[my_c, mx_c], lidar_dist)

    return np.minimum(lidar_dist, map_d).astype(np.float32)


def dist_field_to_grid_msg(
    dist: np.ndarray,
    meta: np.ndarray,
    stamp,
    frame_id: str,
    max_dist: float,
) -> OccupancyGrid:
    """
    Visualize a local distance field as an OccupancyGrid.

    Values near obstacles are bright/high occupancy; free space fades to zero.
    This is for RViz/debugging only, not fed back into the controller.
    """
    res = float(meta[2])
    max_dist = max(float(max_dist), res)
    H, W = dist.shape

    danger = np.clip((max_dist - dist) / max_dist, 0.0, 1.0)
    data = np.rint(100.0 * danger).astype(np.int8)

    msg = OccupancyGrid()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.info.resolution = res
    msg.info.width = int(W)
    msg.info.height = int(H)
    msg.info.origin.position.x = float(meta[0])
    msg.info.origin.position.y = float(meta[1])
    msg.info.origin.orientation.w = 1.0
    msg.data = data.reshape(-1).astype(int).tolist()
    return msg


def occupancy_to_grid_msg(
    occ: np.ndarray,
    meta: np.ndarray,
    stamp,
    frame_id: str,
) -> OccupancyGrid:
    """Visualize the inflated local lidar occupancy grid."""
    H, W = occ.shape
    data = np.where(occ > 0.5, 100, 0).astype(np.int8)

    msg = OccupancyGrid()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.info.resolution = float(meta[2])
    msg.info.width = int(W)
    msg.info.height = int(H)
    msg.info.origin.position.x = float(meta[0])
    msg.info.origin.position.y = float(meta[1])
    msg.info.origin.orientation.w = 1.0
    msg.data = data.reshape(-1).astype(int).tolist()
    return msg


def random_obstacles_marker_msg(
    obstacles: np.ndarray,
    stamp,
    frame_id: str,
) -> MarkerArray:
    markers = MarkerArray()

    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.ns = "mppi_random_obstacles"
    clear.id = 0
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)

    for i, obs in enumerate(obstacles):
        x, y, radius = float(obs[0]), float(obs[1]), float(obs[2])
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = "mppi_random_obstacles"
        m.id = i + 1
        m.type = Marker.CYLINDER
        m.action = Marker.ADD
        m.pose.position.x = x
        m.pose.position.y = y
        m.pose.position.z = 0.1
        m.pose.orientation.w = 1.0
        m.scale.x = 2.0 * radius
        m.scale.y = 2.0 * radius
        m.scale.z = 0.2
        m.color.r = 1.0
        m.color.g = 0.2
        m.color.b = 0.05
        m.color.a = 0.85
        markers.markers.append(m)

    return markers


# ─────────────────────────────────────────────────────────────────────────────
# Misc helpers
# ─────────────────────────────────────────────────────────────────────────────

def yaw_from_quaternion(q) -> float:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return math.atan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))


def quat_from_yaw(yaw: float):
    h = float(yaw) * 0.5
    return (0.0, 0.0, math.sin(h), math.cos(h))


def path_msg_to_array(msg: Path) -> np.ndarray | None:
    if len(msg.poses) < 2:
        return None
    pts = np.empty((len(msg.poses), 3), dtype=np.float32)
    for i, p in enumerate(msg.poses):
        pts[i, 0] = p.pose.position.x
        pts[i, 1] = p.pose.position.y
        pts[i, 2] = yaw_from_quaternion(p.pose.orientation)
    return pts


def rollout_numpy(state: np.ndarray, U: np.ndarray, dt: float, L: float):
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
            f"heading_discount={p.heading_discount}"
        )

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)

        # Load static map (optional)
        map_yaml   = self.get_parameter("map_yaml_path").value
        car_width  = self.get_parameter("car_width").value
        grid_res   = self.get_parameter("grid_resolution").value
        map_result = load_map_dist_field(map_yaml, car_width, grid_res)
        self._sim_obstacles = np.empty((0, 3), dtype=np.float32)
        if map_result is not None:
            self._map_dist, self._map_meta = map_result
            if bool(self.get_parameter("simulate_random_obstacles").value):
                self._map_dist, self._sim_obstacles = add_random_obstacles_to_map(
                    self._map_dist,
                    self._map_meta,
                    self.get_parameter("random_obstacle_count").value,
                    self.get_parameter("random_obstacle_radius").value,
                    self.get_parameter("random_obstacle_min_wall_clearance").value,
                    self.get_parameter("random_obstacle_seed").value,
                )
            self.get_logger().info(
                f"Map loaded: {self._map_dist.shape}  "
                f"res={self._map_meta[2]:.3f} m/cell")
            if len(self._sim_obstacles) > 0:
                self.get_logger().info(
                    f"Simulated random obstacles: {len(self._sim_obstacles)}  "
                    f"radius={self._sim_obstacles[0, 2]:.2f} m")
        else:
            self._map_dist = None
            self._map_meta = None
            if map_yaml:
                self.get_logger().warn(
                    f"map_yaml_path='{map_yaml}' not found — lidar-only mode")
            else:
                self.get_logger().info("No map configured — lidar-only obstacle avoidance")

        self.controller = MPPIController(p)
        self.get_logger().info("JIT warm-up complete ✓")

        self._lock    = threading.Lock()
        self._state   : np.ndarray | None = None
        self._last_pose_xy : np.ndarray | None = None
        self._last_pose_time : float | None = None
        self._path    : np.ndarray | None = None
        self._speeds  : np.ndarray | None = None
        self._occ     : np.ndarray | None = None
        self._dist    : np.ndarray | None = None
        self._og_meta : np.ndarray | None = None

        self._ema_delta : float | None = None
        self._ema_speed : float | None = None
        self._last_wait_log = 0.0
        self._last_drive_log = 0.0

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

        mode = str(self.get_parameter("mode").value)
        odom_topic = str(self.get_parameter("odom_topic").value)
        pose_topic = str(self.get_parameter("pose_topic").value)
        scan_topic = str(self.get_parameter("scan_topic").value)
        path_topic = str(self.get_parameter("path_topic").value)
        speed_topic = str(self.get_parameter("speed_topic").value)
        drive_topic = str(self.get_parameter("drive_topic").value)

        if mode == "hardware":
            self.create_subscription(PoseStamped, pose_topic, self._pose_cb, sensor_qos)
            pose_log = pose_topic
        else:
            self.create_subscription(Odometry, odom_topic, self._odom_cb, sensor_qos)
            pose_log = odom_topic
        self.create_subscription(LaserScan,         scan_topic,  self._scan_cb,  sensor_qos)
        self.create_subscription(Path,              path_topic,  self._path_cb,  latched_qos)
        self.create_subscription(Float32MultiArray, speed_topic, self._speed_cb, latched_qos)

        self._drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, reliable_qos)
        self._traj_pub  = self.create_publisher(Path,                  "/mppi/trajectory", reliable_qos)
        self._occ_pub   = self.create_publisher(OccupancyGrid,         "/mppi/local_occupancy", reliable_qos)
        self._dist_pub  = self.create_publisher(OccupancyGrid,         "/mppi/local_distance",  reliable_qos)
        self._rand_obs_pub = self.create_publisher(MarkerArray,         "/mppi/random_obstacles", latched_qos)
        self._publish_random_obstacles()

        freq = float(self.get_parameter("control_frequency").value)
        self.create_timer(1.0 / freq, self._control_loop)

        self.get_logger().info(
            f"MPPI node ready — mode={mode} pose={pose_log} scan={scan_topic} "
            f"path={path_topic} drive={drive_topic}")

    # ── Parameters ────────────────────────────────────────────────────────────

    def _declare_params(self):
        D = self.declare_parameter
        D("num_samples",        1024)
        D("horizon",            50)
        D("dt",                 0.05)
        D("sigma_delta",        0.08)
        D("sigma_accel",        0.8)
        D("path_bias_weight",   0.30)
        D("path_bias_lookahead", 1.0)
        D("path_bias_speed_gain", 0.15)
        D("temperature",        300.0)
        D("wheelbase",          0.33)
        D("v_min",              0.0)
        D("v_max",              8.0)
        D("min_command_speed",   1.0)
        D("delta_max",          0.35)
        D("accel_min",         -4.0)
        D("accel_max",          4.0)
        D("w_track",           15.0)
        D("w_heading",          3.0)
        D("w_speed",            2.0)
        D("w_smooth",           0.5)
        D("w_obstacle",       100.0)
        D("w_collision",     1500.0)
        D("collision_radius",   0.05)
        D("w_repulsion",       80.0)
        D("repulsion_radius",   0.9)
        D("heading_discount",   0.97)
        D("control_frequency",  20.0)
        D("mode",               "simulation")
        D("odom_topic",         "/ego_racecar/odom")
        D("pose_topic",         "/pf/viz/inferred_pose")
        D("scan_topic",         "/scan")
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
        D("simulate_random_obstacles", False)
        D("random_obstacle_count", 6)
        D("random_obstacle_radius", 0.25)
        D("random_obstacle_min_wall_clearance", 0.6)
        D("random_obstacle_seed", 7)

    def _build_mppi_params(self) -> MPPIParams:
        G = lambda n: self.get_parameter(n).value
        return MPPIParams(
            num_samples      = G("num_samples"),
            horizon          = G("horizon"),
            dt               = G("dt"),
            sigma_delta      = G("sigma_delta"),
            sigma_accel      = G("sigma_accel"),
            path_bias_weight = G("path_bias_weight"),
            path_bias_lookahead = G("path_bias_lookahead"),
            path_bias_speed_gain = G("path_bias_speed_gain"),
            temperature      = G("temperature"),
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
            w_obstacle       = G("w_obstacle"),
            w_collision      = G("w_collision"),
            collision_radius = G("collision_radius"),
            w_repulsion      = G("w_repulsion"),
            repulsion_radius = G("repulsion_radius"),
            heading_discount = G("heading_discount"),
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        vx = float(msg.twist.twist.linear.x)
        s  = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_from_quaternion(msg.pose.pose.orientation),
            vx,
        ], dtype=np.float32)
        with self._lock:
            self._state = s

    def _pose_cb(self, msg: PoseStamped):
        now_s = self.get_clock().now().nanoseconds * 1e-9
        xy = np.array([msg.pose.position.x, msg.pose.position.y], dtype=np.float32)
        yaw = yaw_from_quaternion(msg.pose.orientation)

        v = 0.0
        if self._last_pose_xy is not None and self._last_pose_time is not None:
            dt = max(now_s - self._last_pose_time, 1e-3)
            v = float(np.linalg.norm(xy - self._last_pose_xy) / dt)
            v = float(np.clip(v, 0.0, self.controller.params.v_max))

        s = np.array([xy[0], xy[1], yaw, v], dtype=np.float32)
        with self._lock:
            self._state = s
            self._last_pose_xy = xy
            self._last_pose_time = now_s

    def _scan_cb(self, msg: LaserScan):
        with self._lock:
            state = self._state
        if state is None:
            return

        occ, lidar_dist, meta = laserscan_to_grids(
            msg, float(state[0]), float(state[1]), float(state[2]),
            self.get_parameter("grid_size").value,
            self.get_parameter("grid_resolution").value,
            self.get_parameter("car_width").value,
        )
        # Blend with static map distance field
        dist = blend_dist_fields(lidar_dist, meta, self._map_dist, self._map_meta)

        with self._lock:
            self._occ     = occ
            self._dist    = dist
            self._og_meta = meta

        if bool(self.get_parameter("publish_debug_grids").value):
            stamp = msg.header.stamp
            if stamp.sec == 0 and stamp.nanosec == 0:
                stamp = self.get_clock().now().to_msg()
            frame_id = self._map_frame
            max_dist = float(self.controller.params.repulsion_radius)
            self._occ_pub.publish(occupancy_to_grid_msg(occ, meta, stamp, frame_id))
            self._dist_pub.publish(dist_field_to_grid_msg(dist, meta, stamp, frame_id, max_dist))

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

    def _publish_random_obstacles(self):
        if len(self._sim_obstacles) == 0:
            return
        msg = random_obstacles_marker_msg(
            self._sim_obstacles,
            self.get_clock().now().to_msg(),
            self._map_frame,
        )
        self._rand_obs_pub.publish(msg)

    # ── Control loop ──────────────────────────────────────────────────────────

    def _control_loop(self):
        with self._lock:
            state  = self._state
            path   = self._path
            speeds = self._speeds
            occ    = self._occ
            dist   = self._dist
            meta   = self._og_meta

        if state is None or path is None:
            now_s = self.get_clock().now().nanoseconds * 1e-9
            if now_s - self._last_wait_log > 1.0:
                self._last_wait_log = now_s
                missing = []
                if state is None:
                    if str(self.get_parameter("mode").value) == "hardware":
                        missing.append(str(self.get_parameter("pose_topic").value))
                    else:
                        missing.append(str(self.get_parameter("odom_topic").value))
                if path is None:
                    missing.append(str(self.get_parameter("path_topic").value))
                self.get_logger().warn(f"MPPI waiting for {', '.join(missing)}")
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

        try:
            raw_delta, raw_accel = self.controller.compute(
                jnp.array(state),
                jnp.array(path),
                jnp.array(speeds),
                jnp.array(occ),
                jnp.array(dist),
                jnp.array(meta),
            )
        except Exception as e:
            self.get_logger().error(f"MPPI error: {e}")
            return

        if not (math.isfinite(raw_delta) and math.isfinite(raw_accel)):
            self.get_logger().warn("MPPI NaN — resetting")
            self._ema_delta = None
            self._ema_speed = None
            self.controller.reset()
            return

        # Speed from nearest waypoint — stable, not from accel integration
        dists     = np.linalg.norm(path[:, :2] - state[:2], axis=1)
        nn_idx    = int(np.argmin(dists))
        raw_speed = float(np.clip(speeds[nn_idx], p.v_min, p.v_max))
        min_cmd_speed = float(self.get_parameter("min_command_speed").value)
        if raw_speed <= 1e-3 and min_cmd_speed > 0.0:
            now_s = self.get_clock().now().nanoseconds * 1e-9
            if now_s - self._last_drive_log > 1.0:
                self._last_drive_log = now_s
                self.get_logger().warn(
                    f"Nearest path speed is {raw_speed:.3f}; "
                    f"using min_command_speed={min_cmd_speed:.2f}")
            raw_speed = min_cmd_speed

        if self._ema_delta is None:
            self._ema_delta = raw_delta
            self._ema_speed = raw_speed

        self._ema_delta = alpha_d * raw_delta + (1.0 - alpha_d) * self._ema_delta
        self._ema_speed = alpha_s * raw_speed + (1.0 - alpha_s) * self._ema_speed

        if not (math.isfinite(self._ema_delta) and math.isfinite(self._ema_speed)):
            self._ema_delta = None
            self._ema_speed = None
            return

        fd = float(np.clip(self._ema_delta, -p.delta_max, p.delta_max))
        fs = float(np.clip(self._ema_speed,  p.v_min,     p.v_max))

        drive = AckermannDriveStamped()
        drive.header.stamp                  = self.get_clock().now().to_msg()
        drive.header.frame_id               = self._base_frame
        drive.drive.steering_angle          = fd
        drive.drive.steering_angle_velocity = 0.0
        drive.drive.speed                   = fs
        drive.drive.acceleration            = 0.0
        drive.drive.jerk                    = 0.0
        self._drive_pub.publish(drive)

        now_s = self.get_clock().now().nanoseconds * 1e-9
        if now_s - self._last_drive_log > 2.0:
            self._last_drive_log = now_s
            self.get_logger().info(
                f"drive speed={fs:.2f} steer={fd:.3f} "
                f"raw_speed={raw_speed:.2f} nn={nn_idx} "
                f"scan={'yes' if self._occ is not None else 'no'}")

        self._publish_trajectory(state)

    def _publish_trajectory(self, state0: np.ndarray):
        p   = self.controller.params
        U   = np.array(self.controller.U_nom)
        pts = rollout_numpy(state0, U, p.dt, p.wheelbase)

        msg              = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._map_frame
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
