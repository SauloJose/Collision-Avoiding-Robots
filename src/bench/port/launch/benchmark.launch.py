"""One episode of the benchmark: the simulator node and the controller node.

ros2 launch coppelia_ros2_port benchmark.launch.py method:=orca scenario:=H_env2 real_time:=true
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# name: (default, type, description)
EPISODE = {  # the same values for the two nodes
    "method": ("orca", str, "name of a YAML of conf/methods"),
    "scenario": ("H_env2", str, "name of a scenario of the benchmark"),
    "episode": ("1", int, "number of the episode, from 1"),
    "seed": ("0", int, "base seed"),
    "max_steps": ("500", int, "limit of steps"),
}
SIMULATOR = {
    "drive": ("kinematic", str, "kinematic or dynamic (wheels, differential robots)"),
    "real_time": ("false", bool, "do not run faster than time"),
    "host": ("localhost", str, "computer of CoppeliaSim"),
    "port": ("23000", int, "port of the ZMQ Remote API"),
    "output": ("", str, "JSON of the result; empty: output_dir/COPPELIA/<method>/"),
}


def _parameters(arguments):
    return {
        name: ParameterValue(LaunchConfiguration(name), value_type=kind)
        for name, (_, kind, _) in arguments.items()
    }


def generate_launch_description() -> LaunchDescription:
    simulator = Node(
        package="coppelia_ros2_port",
        executable="simulator",
        output="screen",
        parameters=[_parameters({**EPISODE, **SIMULATOR})],
    )
    controller = Node(
        package="coppelia_ros2_port",
        executable="controller",
        output="screen",
        parameters=[_parameters(EPISODE)],
    )
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(name, default_value=default, description=text)
                for name, (default, _, text) in {**EPISODE, **SIMULATOR}.items()
            ),
            simulator,
            controller,
            # The end of any of the two ends the launch: neither works alone.
            *(
                RegisterEventHandler(OnProcessExit(target_action=node, on_exit=[Shutdown()]))
                for node in (simulator, controller)
            ),
        ]
    )
