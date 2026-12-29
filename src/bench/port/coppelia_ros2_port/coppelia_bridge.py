"""ROS 2 bridge between ``cmd_vel``/``odom`` and a CoppeliaSim differential robot."""

from __future__ import annotations

import math
import time
from typing import Any

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from coppelia_ros2_port.kinematics import (
    diff_drive_wheel_speeds,
    limit_wheel_speeds,
    wrap_angle,
)


class CoppeliaBridge(Node):
    """Drive one differential-drive robot in a running CoppeliaSim scene."""

    def __init__(self) -> None:
        super().__init__("coppelia_bridge")

        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 23000)
        self.declare_parameter("base_path", "/Pioneer_p3dx")
        self.declare_parameter("left_wheel_path", "/Pioneer_p3dx/leftMotor")
        self.declare_parameter("right_wheel_path", "/Pioneer_p3dx/rightMotor")
        self.declare_parameter("wheel_radius", 0.0975)
        self.declare_parameter("wheel_separation", 0.381)
        self.declare_parameter("max_wheel_speed", 10.0)
        self.declare_parameter("left_wheel_sign", 1.0)
        self.declare_parameter("right_wheel_sign", 1.0)
        self.declare_parameter("update_rate", 20.0)
        self.declare_parameter("command_timeout", 0.5)
        self.declare_parameter("command_topic", "cmd_vel")
        self.declare_parameter("odometry_topic", "odom")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("start_simulation", True)
        self.declare_parameter("stop_simulation_on_exit", True)

        self._wheel_radius = float(self.get_parameter("wheel_radius").value)
        self._wheel_separation = float(self.get_parameter("wheel_separation").value)
        self._max_wheel_speed = float(self.get_parameter("max_wheel_speed").value)
        self._left_wheel_sign = float(self.get_parameter("left_wheel_sign").value)
        self._right_wheel_sign = float(self.get_parameter("right_wheel_sign").value)
        self._command_timeout = float(self.get_parameter("command_timeout").value)
        update_rate = float(self.get_parameter("update_rate").value)
        if not math.isfinite(update_rate) or update_rate <= 0.0:
            raise ValueError("update_rate must be finite and positive.")
        if not math.isfinite(self._command_timeout) or self._command_timeout < 0.0:
            raise ValueError("command_timeout must be finite and nonnegative.")
        if self._left_wheel_sign not in (-1.0, 1.0):
            raise ValueError("left_wheel_sign must be either -1.0 or 1.0.")
        if self._right_wheel_sign not in (-1.0, 1.0):
            raise ValueError("right_wheel_sign must be either -1.0 or 1.0.")
        # Validate wheel geometry and the actuator limit before connecting to the simulator.
        diff_drive_wheel_speeds(0.0, 0.0, self._wheel_radius, self._wheel_separation)
        limit_wheel_speeds(0.0, 0.0, self._max_wheel_speed)

        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        client = RemoteAPIClient(
            host=str(self.get_parameter("host").value),
            port=int(self.get_parameter("port").value),
        )
        self._sim: Any = client.getObject("sim")
        self._client = client
        self._base = self._sim.getObject(str(self.get_parameter("base_path").value))
        self._left_wheel = self._sim.getObject(
            str(self.get_parameter("left_wheel_path").value)
        )
        self._right_wheel = self._sim.getObject(
            str(self.get_parameter("right_wheel_path").value)
        )

        self._started_simulation = False
        self._step_simulation = bool(self.get_parameter("start_simulation").value)
        if self._step_simulation:
            self._sim.setStepping(True)
            if self._sim.getSimulationState() == self._sim.simulation_stopped:
                self._sim.startSimulation()
                self._started_simulation = True

        self._linear_command = 0.0
        self._angular_command = 0.0
        self._last_command_time = time.monotonic()
        self._previous_pose: tuple[float, float, float] | None = None
        self._previous_time: float | None = None

        self._command_subscription = self.create_subscription(
            Twist,
            str(self.get_parameter("command_topic").value),
            self._on_command,
            10,
        )
        self._odometry_publisher = self.create_publisher(
            Odometry,
            str(self.get_parameter("odometry_topic").value),
            10,
        )
        self._timer = self.create_timer(1.0 / update_rate, self._update)
        self.get_logger().info(
            "Connected to CoppeliaSim; listening for geometry_msgs/msg/Twist."
        )

    def _on_command(self, message: Twist) -> None:
        self._linear_command = float(message.linear.x)
        self._angular_command = float(message.angular.z)
        self._last_command_time = time.monotonic()

    def _update(self) -> None:
        if time.monotonic() - self._last_command_time > self._command_timeout:
            linear, angular = 0.0, 0.0
        else:
            linear, angular = self._linear_command, self._angular_command

        left, right = diff_drive_wheel_speeds(
            linear, angular, self._wheel_radius, self._wheel_separation
        )
        left, right = limit_wheel_speeds(left, right, self._max_wheel_speed)
        self._sim.setJointTargetVelocity(
            self._left_wheel, self._left_wheel_sign * left
        )
        self._sim.setJointTargetVelocity(
            self._right_wheel, self._right_wheel_sign * right
        )
        if self._step_simulation:
            self._sim.step()
        self._publish_odometry()

    def _publish_odometry(self) -> None:
        position = self._sim.getObjectPosition(self._base, -1)
        orientation = self._sim.getObjectOrientation(self._base, -1)
        now = self.get_clock().now()
        current_time = now.nanoseconds / 1_000_000_000.0
        x, y, yaw = float(position[0]), float(position[1]), float(orientation[2])

        message = Odometry()
        message.header.stamp = now.to_msg()
        message.header.frame_id = str(self.get_parameter("odom_frame").value)
        message.child_frame_id = str(self.get_parameter("base_frame").value)
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.position.z = float(position[2])
        message.pose.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.pose.orientation.w = math.cos(yaw / 2.0)

        if self._previous_pose is not None and self._previous_time is not None:
            elapsed = current_time - self._previous_time
            if elapsed > 0.0:
                previous_x, previous_y, previous_yaw = self._previous_pose
                world_vx = (x - previous_x) / elapsed
                world_vy = (y - previous_y) / elapsed
                message.twist.twist.linear.x = (
                    math.cos(yaw) * world_vx + math.sin(yaw) * world_vy
                )
                message.twist.twist.linear.y = (
                    -math.sin(yaw) * world_vx + math.cos(yaw) * world_vy
                )
                message.twist.twist.angular.z = wrap_angle(yaw - previous_yaw) / elapsed

        self._previous_pose = (x, y, yaw)
        self._previous_time = current_time
        self._odometry_publisher.publish(message)

    def destroy_node(self) -> bool:
        self._sim.setJointTargetVelocity(self._left_wheel, 0.0)
        self._sim.setJointTargetVelocity(self._right_wheel, 0.0)
        if (
            self._started_simulation
            and bool(self.get_parameter("stop_simulation_on_exit").value)
        ):
            self._sim.stopSimulation()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = CoppeliaBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
