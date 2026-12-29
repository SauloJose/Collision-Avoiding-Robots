from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    arguments = [
        DeclareLaunchArgument("host", default_value="localhost"),
        DeclareLaunchArgument("port", default_value="23000"),
        DeclareLaunchArgument("base_path", default_value="/Pioneer_p3dx"),
        DeclareLaunchArgument("left_wheel_path", default_value="/Pioneer_p3dx/leftMotor"),
        DeclareLaunchArgument("right_wheel_path", default_value="/Pioneer_p3dx/rightMotor"),
    ]
    bridge = Node(
        package="coppelia_ros2_port",
        executable="coppelia_bridge",
        name="coppelia_bridge",
        output="screen",
        parameters=[
            {
                "host": LaunchConfiguration("host"),
                "port": ParameterValue(LaunchConfiguration("port"), value_type=int),
                "base_path": LaunchConfiguration("base_path"),
                "left_wheel_path": LaunchConfiguration("left_wheel_path"),
                "right_wheel_path": LaunchConfiguration("right_wheel_path"),
            }
        ],
    )
    return LaunchDescription([*arguments, bridge])
