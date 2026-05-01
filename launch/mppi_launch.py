from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("mppi_ros2")

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time", default_value="false")
    csv_path_arg = DeclareLaunchArgument(
        "csv_path", default_value="",
        description="Absolute path to raceline CSV (x, y, speed_mps)")
    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "mppi_params.yaml"]))

    path_publisher_node = Node(
        package="mppi_ros2",
        executable="global_path_publisher",
        name="global_path_publisher",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "csv_path":     LaunchConfiguration("csv_path"),
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            },
        ],
    )

    mppi_node = Node(
        package="mppi_ros2",
        executable="mppi_node",
        name="mppi_controller",
        output="screen",
        emulate_tty=True,
        parameters=[
            LaunchConfiguration("params_file"),
            {"use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
    )

    return LaunchDescription([
        use_sim_time_arg,
        csv_path_arg,
        params_file_arg,
        path_publisher_node,
        mppi_node,
    ])
