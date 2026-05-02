import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mppi_ros2")
    sim_config = os.path.join(pkg_share, "config", "mppi_sim.yaml")
    hw_config = os.path.join(pkg_share, "config", "mppi_hw.yaml")

    return LaunchDescription([
        DeclareLaunchArgument(
            "config_type",
            default_value="sim",
            description="Choose config: sim or hw",
        ),
        DeclareLaunchArgument(
            "params_file",
            default_value="",
            description="Optional explicit params YAML; overrides config_type",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument(
            "csv_path",
            default_value="",
            description="Absolute path to raceline CSV (x, y, speed_mps)",
        ),
        OpaqueFunction(
            function=launch_setup,
            kwargs={"sim_config": sim_config, "hw_config": hw_config},
        ),
    ])


def launch_setup(context, *args, **kwargs):
    config_type = context.launch_configurations["config_type"]
    explicit_params = context.launch_configurations["params_file"]
    params_file = explicit_params or (
        kwargs["hw_config"] if config_type == "hw" else kwargs["sim_config"]
    )

    log_params = LogInfo(
        msg=["[mppi_launch] Using config_type: ", config_type, " -> ", params_file]
    )

    path_publisher_node = Node(
        package="mppi_ros2",
        executable="global_path_publisher",
        name="global_path_publisher",
        output="screen",
        parameters=[
            params_file,
            {
                "csv_path": LaunchConfiguration("csv_path"),
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            },
        ],
    )

    lidar_processor_node = Node(
        package="mppi_ros2",
        executable="lidar_processor",
        name="lidar_processor",
        output="screen",
        emulate_tty=True,
        parameters=[
            params_file,
            {"use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
    )

    mppi_node = Node(
        package="mppi_ros2",
        executable="mppi_node",
        name="mppi_controller",
        output="screen",
        emulate_tty=True,
        parameters=[
            params_file,
            {"use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
    )

    return [log_params, path_publisher_node, lidar_processor_node, mppi_node]
