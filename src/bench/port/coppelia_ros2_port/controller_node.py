"""ROS 2 node of the method: receives the state of the bodies, publishes the command of each robot.

It never talks to CoppeliaSim. Whatever publishes the same odometry topics (another simulator, or
a localization system) can be in the other side.
"""

from __future__ import annotations

from functools import partial

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from coppelia_ros2_port.ros_messages import (
    command_topic,
    declare_episode_options,
    from_odometry,
    odometry_topic,
    stamp_ns,
    to_command,
)
from coppelia_ros2_port.team_controller import TeamController
from coppelia_ros2_port.world import BodyState


class ControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("controller")
        self.team = TeamController(declare_episode_options(self))
        world = self.team.world
        self._robots = world.names[: len(world.robots)]
        self._names = world.names
        self._states: dict[int, BodyState] = {}
        self._receiving = -1  # stamp (ns) of the states in self._states
        self._decided = -1  # stamp of the last decision, and its commands
        self._commands: np.ndarray | None = None
        self._publishers = [
            self.create_publisher(TwistStamped, command_topic(name), 10) for name in self._robots
        ]
        for i, name in enumerate(self._names):
            self.create_subscription(
                Odometry, odometry_topic(name), partial(self._on_odometry, i), 10
            )
        self.get_logger().info(f"{self.team.method.label} is ready for {len(self._robots)} robots.")

    def _on_odometry(self, body: int, message: Odometry) -> None:
        """Decides when the states of all the bodies, with the same stamp, have arrived."""
        stamp = stamp_ns(message.header.stamp)
        if stamp < self._decided:
            self.get_logger().warning(
                "Time went back: a new episode needs a new controller.", once=True
            )
            return
        if stamp != self._receiving:
            self._states.clear()
            self._receiving = stamp
        self._states[body] = from_odometry(message)
        if len(self._states) < len(self._names):
            return
        states = [self._states[i] for i in range(len(self._names))]
        self._states.clear()
        if stamp != self._decided:  # a repeated state gets the same answer, not a new decision
            self._commands = self.team.decide(states)
            self._decided = stamp
        for name, publisher, command in zip(self._robots, self._publishers, self._commands):
            publisher.publish(
                to_command(command, self.team.method.kinematics, name, message.header.stamp)
            )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = ControllerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            times = node.team.decision_times_ms
            if times:
                print(f"Decision time of the team: median {np.median(times):.2f} ms")
            node.team.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
