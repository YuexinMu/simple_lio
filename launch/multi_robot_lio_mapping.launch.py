from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_robot(context):
    robot = LaunchConfiguration("robot_name").perform(context).strip("/")
    if not robot:
        raise ValueError("robot_name must not be empty")
    parameters = {
        "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
        "nearest_neighbor_type": ParameterValue(LaunchConfiguration("nearest_neighbor_type"), value_type=int),
        "path_save_en": ParameterValue(LaunchConfiguration("save_path"), value_type=bool),
        "common.log_dir": str(Path(LaunchConfiguration("log_dir").perform(context)) / robot),
        "pcd_save.directory": str(Path(LaunchConfiguration("log_dir").perform(context)) / robot / "pcd"),
    }
    for name in ("body_frame", "init_frame", "base_frame"):
        parameters["lio_base." + name] = robot + "/" + LaunchConfiguration(name).perform(context)
    return [Node(package="simple_lio", executable="run_lio_mapping", name="simple_lio",
                 namespace=robot, output="screen",
                 parameters=[LaunchConfiguration("config"), parameters])]


def generate_launch_description():
    share = Path(get_package_share_directory("simple_lio"))
    defaults = {
        "robot_name": "sct1", "config": str(share / "config" / "lio_ouster64.yaml"),
        "body_frame": "ouster_lidar_link", "init_frame": "odom", "base_frame": "ouster_lidar_link",
        "use_sim_time": "false", "nearest_neighbor_type": "1", "save_path": "true", "log_dir": "log",
    }
    return LaunchDescription([
        DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()
    ] + [OpaqueFunction(function=launch_robot)])
