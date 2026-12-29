"""Conversions between the ROS 2 messages and the types of the port. Names of the topics."""

from __future__ import annotations

from builtin_interfaces.msg import Time
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.node import Node

from coppelia_ros2_port.kinematics import quaternion_yaw, yaw_quaternion
from coppelia_ros2_port.world import BodyState, EpisodeOptions

WORLD_FRAME = "map"
NANOSECONDS = 1_000_000_000


def odometry_topic(name: str) -> str:
    return f"/{name}/odom"


def command_topic(name: str) -> str:
    return f"/{name}/cmd_vel"


def step_stamp(step: int, dt: float) -> Time:
    """Simulated time of a step. It identifies the step in every message."""
    total = round(step * dt * NANOSECONDS)
    return Time(sec=total // NANOSECONDS, nanosec=total % NANOSECONDS)


def stamp_ns(stamp: Time) -> int:
    return stamp.sec * NANOSECONDS + stamp.nanosec


def to_odometry(name: str, state: BodyState, stamp: Time) -> Odometry:
    message = Odometry()
    message.header.stamp = stamp
    message.header.frame_id = WORLD_FRAME
    message.child_frame_id = f"{name}/base_link"
    pose, twist = message.pose.pose, message.twist.twist
    pose.position.x, pose.position.y = state.x, state.y
    q = pose.orientation
    q.x, q.y, q.z, q.w = yaw_quaternion(state.theta)
    twist.linear.x, twist.linear.y = state.vx, state.vy
    twist.angular.z = state.w
    return message


def from_odometry(message: Odometry) -> BodyState:
    pose, twist = message.pose.pose, message.twist.twist
    q = pose.orientation
    return BodyState(
        pose.position.x, pose.position.y, quaternion_yaw(q.x, q.y, q.z, q.w),
        twist.linear.x, twist.linear.y, twist.angular.z,
    )  # fmt: skip


def to_command(command: np.ndarray, kinematics: str, name: str, stamp: Time) -> TwistStamped:
    """[v, w] ("diff") or [forward, lateral] ("omni"), in the frame of the robot."""
    message = TwistStamped()
    message.header.stamp = stamp
    message.header.frame_id = f"{name}/base_link"
    message.twist.linear.x = float(command[0])
    if kinematics == "diff":
        message.twist.angular.z = float(command[1])
    else:
        message.twist.linear.y = float(command[1])
    return message


def from_command(message: TwistStamped, kinematics: str) -> tuple[float, float]:
    twist = message.twist
    return twist.linear.x, twist.angular.z if kinematics == "diff" else twist.linear.y


def declare_episode_options(node: Node) -> EpisodeOptions:
    """One ROS parameter for each field of ``EpisodeOptions``, with the same defaults."""
    values = {
        name: node.declare_parameter(name, field.default).value
        for name, field in EpisodeOptions.__dataclass_fields__.items()
    }
    return EpisodeOptions(**values)
