from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("simple_lio"))
    arguments = [
        DeclareLaunchArgument("config", default_value=str(share / "config" / "ouster64.yaml")),
        DeclareLaunchArgument("use_sim_time", default_value='false'),
        DeclareLaunchArgument("nearest_neighbor_type", default_value='1'),
        DeclareLaunchArgument("rviz", default_value='false'),
        DeclareLaunchArgument("save_path", default_value='true'),
        DeclareLaunchArgument("log_dir", default_value='log'),
        DeclareLaunchArgument("namespace", default_value=''),
    ]
    parameters = {
        "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
        "nearest_neighbor_type": ParameterValue(LaunchConfiguration("nearest_neighbor_type"), value_type=int),
        "path_save_en": ParameterValue(LaunchConfiguration("save_path"), value_type=bool),
        "common.log_dir": ParameterValue(LaunchConfiguration("log_dir"), value_type=str),
    }
    return LaunchDescription(arguments + [
        Node(package="simple_lio", executable="run_lio_mapping", name="simple_lio",
             namespace=LaunchConfiguration("namespace"), output="screen",
             parameters=[LaunchConfiguration("config"), parameters]),
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", str(share / "config" / "rviz" / "loam_livox.rviz")],
             parameters=[{"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
