"""ROS 2 node of the simulator: owns the CoppeliaSim scene, the clock, and the metrics.

Every step: publishes the state of each body, waits for the command of every robot for that
state (same stamp), and only then advances the simulation. This lockstep gives the synchronous
episode of the benchmark, whatever the delay of the topics or of the method.
"""

from __future__ import annotations

from functools import partial

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock

from coppelia_ros2_port.coppelia_scene import CoppeliaScene
from coppelia_ros2_port.episode import Episode, summary
from coppelia_ros2_port.ros_messages import (
    command_topic,
    declare_episode_options,
    from_command,
    odometry_topic,
    stamp_ns,
    step_stamp,
    to_odometry,
)
from src.bench.methods import get_method

REPUBLISH_PERIOD = 0.5  # s of real time


class SimulatorNode(Node):
    def __init__(self) -> None:
        super().__init__("simulator")
        options = declare_episode_options(self)
        host = self.declare_parameter("host", "localhost").value
        port = self.declare_parameter("port", 23000).value
        drive = self.declare_parameter("drive", "kinematic").value
        real_time = self.declare_parameter("real_time", False).value
        self._output = self.declare_parameter("output", "").value

        self._kinematics = get_method(options.method).kinematics
        self.episode = Episode(options, CoppeliaScene(host, port), drive=drive, real_time=real_time)
        world = self.episode.world
        self._names = world.names
        self._commands: dict[int, tuple[float, float]] = {}
        self._clock = self.create_publisher(Clock, "/clock", 10)
        self._odometry = [
            self.create_publisher(Odometry, odometry_topic(name), 10) for name in self._names
        ]
        for i in range(len(world.robots)):
            self.create_subscription(
                TwistStamped, command_topic(self._names[i]), partial(self._on_command, i), 10
            )
        # The controller may start later and miss the first state: it is sent again until the
        # commands arrive.
        self._waited = False
        self.create_timer(REPUBLISH_PERIOD, self._on_timer)
        self.get_logger().info(
            f"{options.scenario}: {len(world.robots)} robots, {len(world.moving)} moving "
            f"obstacles, {drive} drive. Waiting for the commands of the controller."
        )
        self._publish()

    def _publish(self) -> None:
        self._waited = False
        self._stamp = step_stamp(self.episode.steps, self.episode.world.dt)
        self._clock.publish(Clock(clock=self._stamp))
        for name, publisher, state in zip(self._names, self._odometry, self.episode.states()):
            publisher.publish(to_odometry(name, state, self._stamp))

    def _on_timer(self) -> None:
        if self._waited and not self.episode.finished:
            self._publish()
        self._waited = True

    def _on_command(self, robot: int, message: TwistStamped) -> None:
        if self.episode.finished or stamp_ns(message.header.stamp) != stamp_ns(self._stamp):
            return  # answer to a state that has already passed
        self._commands[robot] = from_command(message, self._kinematics)
        count = len(self.episode.world.robots)
        if len(self._commands) < count:
            return
        commands = np.array([self._commands[i] for i in range(count)])
        self._commands.clear()
        self.episode.step(commands)
        self._publish()
        if self.episode.finished:
            path = self.episode.save_result(self._output or None)
            self.get_logger().info(f"End. {summary(self.episode.result())}")
            self.get_logger().info(f"Result: {path}")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = SimulatorNode()
        while rclpy.ok() and not node.episode.finished:
            rclpy.spin_once(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.episode.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
