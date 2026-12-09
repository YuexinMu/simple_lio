from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = Path(get_package_share_directory("simple_lio"))
    defaults = {"robot1_name": "sct1", "robot2_name": "sct2", "use_sim_time": "false",
                "save_path": "true", "log_dir": "log", "nearest_neighbor_type": "1"}
    actions = [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()]
    for name in ("robot1_name", "robot2_name"):
        arguments = {key: LaunchConfiguration(key) for key in
                     ("use_sim_time", "save_path", "log_dir", "nearest_neighbor_type")}
        arguments["robot_name"] = LaunchConfiguration(name)
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / "launch" / "multi_robot_lio_mapping.launch.py")),
            launch_arguments=arguments.items()))
    return LaunchDescription(actions)
