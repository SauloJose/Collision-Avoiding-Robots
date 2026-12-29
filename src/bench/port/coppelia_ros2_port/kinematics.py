"""Small, ROS-independent differential-drive helpers."""

from __future__ import annotations

import math


def diff_drive_wheel_speeds(
    linear: float, angular: float, wheel_radius: float, wheel_separation: float
) -> tuple[float, float]:
    """Convert body velocity ``(v, w)`` to left and right wheel angular speeds."""
    values = (linear, angular, wheel_radius, wheel_separation)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Velocity and wheel geometry values must be finite.")
    if wheel_radius <= 0.0 or wheel_separation <= 0.0:
        raise ValueError("Wheel radius and separation must be positive.")
    half_track_speed = angular * wheel_separation / 2.0
    return (
        (linear - half_track_speed) / wheel_radius,
        (linear + half_track_speed) / wheel_radius,
    )


def limit_wheel_speeds(
    left: float, right: float, max_wheel_speed: float
) -> tuple[float, float]:
    """Scale both wheel speeds equally to preserve the requested curvature."""
    if not all(math.isfinite(value) for value in (left, right, max_wheel_speed)):
        raise ValueError("Wheel speeds and their limit must be finite.")
    if max_wheel_speed <= 0.0:
        raise ValueError("Maximum wheel speed must be positive.")
    largest_speed = max(abs(left), abs(right))
    if largest_speed <= max_wheel_speed:
        return left, right
    scale = max_wheel_speed / largest_speed
    return left * scale, right * scale


def wrap_angle(angle: float) -> float:
    """Return an angle in radians in the interval ``[-pi, pi)``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Quaternion ``(x, y, z, w)`` of a rotation around the vertical axis."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def quaternion_yaw(x: float, y: float, z: float, w: float) -> float:
    """Heading of a quaternion, in ``[-pi, pi]``. Small roll and pitch are ignored."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def planar_pose(x: float, y: float, yaw: float, z: float = 0.0) -> list[float]:
    """CoppeliaSim pose ``[x, y, z, qx, qy, qz, qw]``."""
    return [float(x), float(y), float(z), *yaw_quaternion(float(yaw))]


def pose_yaw(pose: list[float]) -> float:
    """Heading of a CoppeliaSim pose."""
    return quaternion_yaw(*(float(value) for value in pose[3:7]))
