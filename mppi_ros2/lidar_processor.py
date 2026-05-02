"""
lidar_processor.py
Centralized LiDAR perception for MPPI and path selection.

Publishes:
  /perception/local_occupancy   nav_msgs/OccupancyGrid   inflated LiDAR hits
  /perception/dynamic_occupancy nav_msgs/OccupancyGrid   hits not explained by map
  /perception/local_distance    std_msgs/Float32MultiArray
  /perception/ftg_steering      std_msgs/Float32
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from scipy.ndimage import binary_dilation

from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray

from .mppi_node import (
    blend_dist_fields,
    follow_the_gap,
    laserscan_to_grids,
    load_map_dist_field,
    yaw_from_quaternion,
)


def grid_msg_from_array(grid: np.ndarray, meta: np.ndarray, frame_id: str, stamp) -> OccupancyGrid:
    msg = OccupancyGrid()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.info.height = int(grid.shape[0])
    msg.info.width = int(grid.shape[1])
    msg.info.resolution = float(meta[2])
    msg.info.origin.position.x = float(meta[0])
    msg.info.origin.position.y = float(meta[1])
    msg.info.origin.orientation.w = 1.0
    msg.data = (np.clip(grid, 0.0, 1.0) * 100.0).astype(np.int8).ravel().tolist()
    return msg


def distance_msg_from_array(dist: np.ndarray, meta: np.ndarray) -> Float32MultiArray:
    msg = Float32MultiArray()
    header = np.array([meta[0], meta[1], meta[2], dist.shape[1], dist.shape[0]], dtype=np.float32)
    msg.data = np.concatenate([header, dist.astype(np.float32).ravel()]).tolist()
    return msg


class LidarProcessor(Node):

    def __init__(self):
        super().__init__("lidar_processor")
        self._declare_params()

        self._state: np.ndarray | None = None
        self._map_frame = str(self.get_parameter("map_frame").value)

        map_yaml = str(self.get_parameter("map_yaml_path").value)
        car_width = float(self.get_parameter("car_width").value)
        grid_res = float(self.get_parameter("grid_resolution").value)
        map_result = load_map_dist_field(map_yaml, car_width, grid_res)
        if map_result is not None:
            self._map_dist, self._map_meta = map_result
            self.get_logger().info(f"Map loaded for lidar filtering: {self._map_dist.shape}")
        else:
            self._map_dist = self._map_meta = None
            self.get_logger().info("No map loaded for lidar filtering")

        sq = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, depth=1)
        rq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                        history=HistoryPolicy.KEEP_LAST, depth=1)

        mode = str(self.get_parameter("mode").value)
        if mode == "hardware":
            self.create_subscription(
                PoseStamped, str(self.get_parameter("pose_topic").value), self._pose_cb, sq)
        else:
            self.create_subscription(
                Odometry, str(self.get_parameter("odom_topic").value), self._odom_cb, sq)
        self.create_subscription(
            LaserScan, str(self.get_parameter("scan_topic").value), self._scan_cb, sq)

        self._occ_pub = self.create_publisher(
            OccupancyGrid, str(self.get_parameter("local_occupancy_topic").value), rq)
        self._dyn_pub = self.create_publisher(
            OccupancyGrid, str(self.get_parameter("dynamic_occupancy_topic").value), rq)
        self._dist_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("distance_topic").value), rq)
        self._ftg_pub = self.create_publisher(
            Float32, str(self.get_parameter("ftg_topic").value), rq)

        self.get_logger().info(f"LidarProcessor ready: mode={mode}")

    def _declare_params(self):
        D = self.declare_parameter
        D("mode", "simulation")
        D("odom_topic", "/ego_racecar/odom")
        D("pose_topic", "/pf/viz/inferred_pose")
        D("scan_topic", "/scan")
        D("map_frame", "map")
        D("grid_size", 10.0)
        D("grid_resolution", 0.05)
        D("car_width", 0.30)
        D("map_yaml_path", "")
        D("map_filter_distance", 0.15)
        D("local_occupancy_topic", "/perception/local_occupancy")
        D("dynamic_occupancy_topic", "/perception/dynamic_occupancy")
        D("distance_topic", "/perception/local_distance")
        D("ftg_topic", "/perception/ftg_steering")
        D("ftg_bubble_radius", 0.5)
        D("ftg_max_range", 3.0)
        D("ftg_lookahead", 1.5)
        D("wheelbase", 0.33)

    def _odom_cb(self, msg: Odometry):
        self._state = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_from_quaternion(msg.pose.pose.orientation),
        ], dtype=np.float32)

    def _pose_cb(self, msg: PoseStamped):
        self._state = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            yaw_from_quaternion(msg.pose.orientation),
        ], dtype=np.float32)

    def _scan_cb(self, msg: LaserScan):
        if self._state is None:
            return

        car_x, car_y, car_yaw = map(float, self._state)
        raw_occ, occ, lidar_dist, meta = laserscan_to_grids(
            msg, car_x, car_y, car_yaw,
            float(self.get_parameter("grid_size").value),
            float(self.get_parameter("grid_resolution").value),
            float(self.get_parameter("car_width").value),
            return_raw=True,
        )
        dist = blend_dist_fields(lidar_dist, meta, self._map_dist, self._map_meta)
        dynamic_raw = self._dynamic_obstacle_grid(raw_occ, meta)
        dynamic_occ = self._inflate_grid(dynamic_raw, float(meta[2]))

        stamp = self.get_clock().now().to_msg()
        self._occ_pub.publish(grid_msg_from_array(occ, meta, self._map_frame, stamp))
        self._dyn_pub.publish(grid_msg_from_array(dynamic_occ, meta, self._map_frame, stamp))
        self._dist_pub.publish(distance_msg_from_array(dist, meta))

        ftg = follow_the_gap(
            ranges=msg.ranges,
            angle_min=msg.angle_min,
            angle_inc=msg.angle_increment,
            range_min=msg.range_min,
            range_max=msg.range_max,
            bubble_radius=float(self.get_parameter("ftg_bubble_radius").value),
            max_range=float(self.get_parameter("ftg_max_range").value),
            wheelbase=float(self.get_parameter("wheelbase").value),
            lookahead=float(self.get_parameter("ftg_lookahead").value),
        )
        ftg_msg = Float32()
        ftg_msg.data = ftg
        self._ftg_pub.publish(ftg_msg)

    def _dynamic_obstacle_grid(self, occ: np.ndarray, meta: np.ndarray) -> np.ndarray:
        if self._map_dist is None or self._map_meta is None:
            return occ

        threshold = float(self.get_parameter("map_filter_distance").value)
        h, w = occ.shape
        res = float(meta[2])
        ox_l = float(meta[0])
        oy_l = float(meta[1])
        ox_m = float(self._map_meta[0])
        oy_m = float(self._map_meta[1])
        res_m = float(self._map_meta[2])
        yaw_m = float(self._map_meta[3]) if len(self._map_meta) > 3 else 0.0
        map_h, map_w = self._map_dist.shape

        iy, ix = np.mgrid[0:h, 0:w]
        gx = ox_l + (ix + 0.5) * res
        gy = oy_l + (iy + 0.5) * res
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
        in_map = (mx >= 0) & (mx < map_w) & (my >= 0) & (my < map_h)
        mx_c = np.clip(mx, 0, map_w - 1)
        my_c = np.clip(my, 0, map_h - 1)
        map_clearance = np.where(in_map, self._map_dist[my_c, mx_c], np.inf)
        return np.where((occ > 0.5) & (map_clearance > threshold), 1.0, 0.0).astype(np.float32)

    def _inflate_grid(self, occ: np.ndarray, resolution: float) -> np.ndarray:
        if not np.any(occ > 0.5):
            return np.zeros_like(occ, dtype=np.float32)

        car_width = float(self.get_parameter("car_width").value)
        inflate = max(1, int(math.ceil((car_width / 2.0) / resolution)))
        struct = np.ones((2 * inflate + 1, 2 * inflate + 1), dtype=bool)
        return binary_dilation(occ > 0.5, structure=struct).astype(np.float32)


def main(args=None):
    rclpy.init(args=args)
    node = LidarProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
